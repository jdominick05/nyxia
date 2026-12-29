use super::*;

#[test]
fn staged_diag_deduper_budgets_are_independent_per_stage() {
    let sgpr: StagedDiagDeduper<u32> = StagedDiagDeduper::new(MAX_FSSM_SGPR_DIAG_LINES);
    for i in 0..MAX_FSSM_SGPR_DIAG_LINES {
        assert!(sgpr.try_acquire(Some(ShaderStage::Compute), i));
    }
    assert!(sgpr.is_full(Some(ShaderStage::Compute)));
    assert!(!sgpr.try_acquire(Some(ShaderStage::Compute), 999));
    for stage in [ShaderStage::Fragment, ShaderStage::Vertex] {
        assert!(!sgpr.is_full(Some(stage)));
        for i in 0..MAX_FSSM_SGPR_DIAG_LINES {
            assert!(sgpr.try_acquire(Some(stage), i));
        }
        assert_eq!(sgpr.emitted_count(Some(stage)), MAX_FSSM_SGPR_DIAG_LINES);
        assert!(!sgpr.try_acquire(Some(stage), 999));
    }
    assert!(!sgpr.is_full(None));
    assert!(sgpr.try_acquire(None, 0));
    assert_eq!(sgpr.emitted_count(None), 1);

    let hdr: StagedDiagDeduper<u32> = StagedDiagDeduper::new(MAX_FSSM_HDR_DIAG_LINES);
    for stage in [
        ShaderStage::Compute,
        ShaderStage::Fragment,
        ShaderStage::Vertex,
    ] {
        for i in 0..MAX_FSSM_HDR_DIAG_LINES {
            assert!(hdr.try_acquire(Some(stage), i));
        }
        assert!(hdr.is_full(Some(stage)));
        assert_eq!(hdr.emitted_count(Some(stage)), MAX_FSSM_HDR_DIAG_LINES);
    }

    let vgpr: StagedDiagDeduper<u32> = StagedDiagDeduper::new(MAX_FSSM_VGPR_DIAG_LINES);
    assert_eq!(MAX_FSSM_VGPR_DIAG_LINES, 32);
    for stage in [
        ShaderStage::Compute,
        ShaderStage::Fragment,
        ShaderStage::Vertex,
    ] {
        for i in 0..MAX_FSSM_VGPR_DIAG_LINES {
            assert!(vgpr.try_acquire(Some(stage), i));
        }
        assert!(vgpr.is_full(Some(stage)));
        assert_eq!(vgpr.emitted_count(Some(stage)), MAX_FSSM_VGPR_DIAG_LINES);
    }
}

#[test]
fn normalize_spv_err_for_dedup_replaces_hex_pc_offsets() {
    assert_eq!(
        normalize_spv_err_for_dedup("GFX10 code at 0x0: s_movrels_b32 is not supported"),
        "GFX10 code at 0x<pc>: s_movrels_b32 is not supported"
    );
    assert_eq!(
        normalize_spv_err_for_dedup("GFX10 code at 0x1aF0: pc pointer read as data"),
        "GFX10 code at 0x<pc>: pc pointer read as data"
    );
    assert_eq!(
        normalize_spv_err_for_dedup("at 0xDEAD: first; at 0x09bf: second"),
        "at 0x<pc>: first; at 0x<pc>: second"
    );
    assert_eq!(normalize_spv_err_for_dedup("at 0x10:"), "at 0x<pc>:");
    // Non-matching strings remain unchanged.
    for unchanged in [
        "bad op without pc offset",
        "GFX10 code at 0x: empty hex",
        "GFX10 code at 0x12g: non-hex",
        "value 0x1234: not preceded by at",
    ] {
        assert_eq!(normalize_spv_err_for_dedup(unchanged), unchanged);
    }
}

#[test]
fn spv_err_diag_deduper_isolates_stages_and_caps_samples_per_sig() {
    let deduper = SpvErrDiagDeduper::new(
        MAX_FSSM_SPV_ERR_DIAG_LINES,
        MAX_FSSM_SPV_ERR_SAMPLES_PER_SIG,
    );
    assert_eq!(MAX_FSSM_SPV_ERR_DIAG_LINES, 64);
    assert_eq!(MAX_FSSM_SPV_ERR_SAMPLES_PER_SIG, 4);

    let mk = |stage: ShaderStage, phase: &'static str, err: &str, op: &str, sec: u32| {
        let norm = normalize_spv_err_for_dedup(err);
        let s = stage_label(Some(stage));
        (
            (s, phase, err.to_string(), (sec, 0x100, 0x120, 0, 0, None)),
            (s, phase, norm, op.to_string()),
        )
    };

    // Exhaust Compute budget (16 distinct signatures x 4 samples = 64).
    for sig in 0..16u32 {
        for sample in 1..=MAX_FSSM_SPV_ERR_SAMPLES_PER_SIG {
            let err = format!("GFX10 code at 0x{:x}: cs_err_{sig}", sample * 0x10);
            let (exact, sig_key) = mk(ShaderStage::Compute, "emit_compute", &err, "s_nop", sample);
            assert_eq!(
                deduper.try_acquire(Some(ShaderStage::Compute), exact, sig_key),
                Some((sample, MAX_FSSM_SPV_ERR_SAMPLES_PER_SIG))
            );
        }
    }
    assert!(deduper.is_full(Some(ShaderStage::Compute)));
    assert_eq!(
        deduper.emitted_count(Some(ShaderStage::Compute)),
        MAX_FSSM_SPV_ERR_DIAG_LINES
    );
    let (extra_cs_exact, extra_cs_sig) = mk(
        ShaderStage::Compute,
        "emit_compute",
        "GFX10 code at 0x8: overflow",
        "s_nop",
        1,
    );
    assert_eq!(
        deduper.try_acquire(Some(ShaderStage::Compute), extra_cs_exact, extra_cs_sig),
        None
    );

    // Fragment still gets its full 64-line budget; 10 errors with the same
    // normalized signature and err_op at different PCs cap at 4, leaving room for others.
    assert!(!deduper.is_full(Some(ShaderStage::Fragment)));
    let mut emitted_same_sig = 0u32;
    for i in 1..=10u32 {
        let err = format!("GFX10 code at 0x{:x}: pc pointer read as data", i * 0x10);
        let (exact, sig_key) = mk(ShaderStage::Fragment, "ir_build", &err, "s_mov_b64", i);
        let res = deduper.try_acquire(Some(ShaderStage::Fragment), exact.clone(), sig_key.clone());
        if i <= MAX_FSSM_SPV_ERR_SAMPLES_PER_SIG {
            assert_eq!(res, Some((i, MAX_FSSM_SPV_ERR_SAMPLES_PER_SIG)));
            emitted_same_sig += 1;
            // Exact duplicate (same err + hdr_fingerprint) never logs twice.
            assert_eq!(
                deduper.try_acquire(Some(ShaderStage::Fragment), exact, sig_key),
                None
            );
        } else {
            assert_eq!(res, None);
        }
    }
    assert_eq!(emitted_same_sig, MAX_FSSM_SPV_ERR_SAMPLES_PER_SIG);
    assert_eq!(
        deduper.emitted_count(Some(ShaderStage::Fragment)),
        MAX_FSSM_SPV_ERR_SAMPLES_PER_SIG
    );

    // Same normalized message with a different err_op gets its own sample bucket.
    let (diff_op_exact, diff_op_sig) = mk(
        ShaderStage::Fragment,
        "ir_build",
        "GFX10 code at 0x10: pc pointer read as data",
        "s_swappc_b64",
        50,
    );
    assert_eq!(
        deduper.try_acquire(Some(ShaderStage::Fragment), diff_op_exact, diff_op_sig),
        Some((1, MAX_FSSM_SPV_ERR_SAMPLES_PER_SIG))
    );

    // A distinct signature in Fragment emits cleanly with sample 1/4.
    let (distinct_exact, distinct_sig) = mk(
        ShaderStage::Fragment,
        "emit_fragment",
        "GFX10 code at 0x200: distinct fragment failure",
        "v_add_f32",
        99,
    );
    assert_eq!(
        deduper.try_acquire(Some(ShaderStage::Fragment), distinct_exact, distinct_sig),
        Some((1, MAX_FSSM_SPV_ERR_SAMPLES_PER_SIG))
    );

    // Fill remaining Fragment budget and verify Vertex still has full 64 lines.
    let mut frag_total = deduper.emitted_count(Some(ShaderStage::Fragment));
    for sig in 0..80u32 {
        if frag_total >= MAX_FSSM_SPV_ERR_DIAG_LINES {
            break;
        }
        let err = format!("GFX10 code at 0x4: frag_other_{sig}");
        let (exact, sig_key) = mk(ShaderStage::Fragment, "emit_fragment", &err, "s_nop", sig);
        if deduper
            .try_acquire(Some(ShaderStage::Fragment), exact, sig_key)
            .is_some()
        {
            frag_total += 1;
        }
    }
    assert_eq!(frag_total, MAX_FSSM_SPV_ERR_DIAG_LINES);
    assert!(deduper.is_full(Some(ShaderStage::Fragment)));

    for i in 0..MAX_FSSM_SPV_ERR_DIAG_LINES {
        let err = format!("GFX10 code at 0x4: vert_err_{i}");
        let (exact, sig_key) = mk(ShaderStage::Vertex, "emit_vertex", &err, "s_nop", i);
        assert_eq!(
            deduper.try_acquire(Some(ShaderStage::Vertex), exact, sig_key),
            Some((1, MAX_FSSM_SPV_ERR_SAMPLES_PER_SIG))
        );
    }
    assert!(deduper.is_full(Some(ShaderStage::Vertex)));
    assert_eq!(
        deduper.emitted_count(Some(ShaderStage::Vertex)),
        MAX_FSSM_SPV_ERR_DIAG_LINES
    );
}

#[test]
fn movrel_window_has_write_requires_distinct_inst_and_matching_base() {
    let mut local_written = HashSet::new();
    local_written.insert(6u8);
    let movrel_writes = vec![((0usize, 2usize), 8u8)];

    // Positive: direct local write to base.
    assert!(movrel_window_has_write(&local_written, &[], (0, 0), 6));
    // Positive: indirect write to same base from a different instruction in same block.
    assert!(movrel_window_has_write(
        &local_written,
        &movrel_writes,
        (0, 3),
        8
    ));
    // Positive: indirect write to same base from a different block (even same inst index).
    assert!(movrel_window_has_write(
        &local_written,
        &movrel_writes,
        (1, 2),
        8
    ));

    // Negative: same instruction cannot self-prove its own destination window.
    assert!(!movrel_window_has_write(
        &local_written,
        &movrel_writes,
        (0, 2),
        8
    ));
    // Negative: indirect write at a lower base (v8) does not prove v9 or v10.
    assert!(!movrel_window_has_write(
        &local_written,
        &movrel_writes,
        (0, 3),
        9
    ));
    assert!(!movrel_window_has_write(
        &local_written,
        &movrel_writes,
        (0, 3),
        10
    ));
    // Negative: indirect write at a higher base (v8) does not prove v7.
    assert!(!movrel_window_has_write(
        &local_written,
        &movrel_writes,
        (0, 3),
        7
    ));
    // Negative: direct write to a lower register (v6) does not prove v8.
    assert!(!movrel_window_has_write(&local_written, &[], (0, 3), 8));
}

#[test]
fn diag_deduper_deduplicates_and_enforces_exact_cap() {
    let sgpr_deduper: DiagDeduper<u32> = DiagDeduper::new(MAX_FSSM_SGPR_DIAG_LINES);
    for i in 0..MAX_FSSM_SGPR_DIAG_LINES {
        assert!(!sgpr_deduper.is_full());
        assert!(sgpr_deduper.try_acquire(i), "first insert of {i}");
        // Duplicates must never consume cap slots.
        assert!(!sgpr_deduper.try_acquire(i), "duplicate insert of {i}");
    }
    assert!(sgpr_deduper.is_full());
    assert_eq!(sgpr_deduper.emitted_count(), MAX_FSSM_SGPR_DIAG_LINES);
    assert!(!sgpr_deduper.try_acquire(MAX_FSSM_SGPR_DIAG_LINES));
    assert!(!sgpr_deduper.try_acquire(MAX_FSSM_SGPR_DIAG_LINES + 1));

    let hdr_deduper: DiagDeduper<u32> = DiagDeduper::new(MAX_FSSM_HDR_DIAG_LINES);
    for i in 0..MAX_FSSM_HDR_DIAG_LINES {
        assert!(hdr_deduper.try_acquire(i));
        assert!(!hdr_deduper.try_acquire(i));
    }
    assert!(hdr_deduper.is_full());
    assert_eq!(hdr_deduper.emitted_count(), MAX_FSSM_HDR_DIAG_LINES);
    assert!(!hdr_deduper.try_acquire(MAX_FSSM_HDR_DIAG_LINES));

    let vgpr_deduper: DiagDeduper<u32> = DiagDeduper::new(MAX_FSSM_VGPR_DIAG_LINES);
    for i in 0..MAX_FSSM_VGPR_DIAG_LINES {
        assert!(vgpr_deduper.try_acquire(i));
        assert!(!vgpr_deduper.try_acquire(i));
    }
    assert!(vgpr_deduper.is_full());
    assert_eq!(vgpr_deduper.emitted_count(), MAX_FSSM_VGPR_DIAG_LINES);
    assert!(!vgpr_deduper.try_acquire(MAX_FSSM_VGPR_DIAG_LINES));

    let spv_err_deduper: DiagDeduper<u32> = DiagDeduper::new(MAX_FSSM_SPV_ERR_DIAG_LINES);
    for i in 0..MAX_FSSM_SPV_ERR_DIAG_LINES {
        assert!(spv_err_deduper.try_acquire(i));
        assert!(!spv_err_deduper.try_acquire(i));
    }
    assert!(spv_err_deduper.is_full());
    assert_eq!(spv_err_deduper.emitted_count(), MAX_FSSM_SPV_ERR_DIAG_LINES);
    assert!(!spv_err_deduper.try_acquire(MAX_FSSM_SPV_ERR_DIAG_LINES));
}

#[test]
fn collect_uncovered_sgpr_insts_reports_unique_mnemonics_and_operands() {
    // s_load_dwordx4 s[4:7], s[0:1], 0x0  (SMEM op 0x02, sdata=4, sbase=0, soffset=NULL/125)
    // s_add_u32 s8, s2, s3
    // s_add_u32 s8, s2, s3 (duplicate mnemonic+dst+operands -> deduplicated)
    // s_add_u32 s9, s2, s3 (distinct dst -> reported separately)
    // s_endpgm
    let words = [
        0xF400_0000u32 | (0x02 << 18) | (4 << 6),
        125u32 << 25,
        0x8000_0000u32 | (8 << 16) | (3 << 8) | 2,
        0x8000_0000u32 | (8 << 16) | (3 << 8) | 2,
        0x8000_0000u32 | (9 << 16) | (3 << 8) | 2,
        S_ENDPGM,
    ];
    let mut isa = Vec::with_capacity(words.len() * 4);
    for w in words {
        isa.extend_from_slice(&w.to_le_bytes());
    }
    let program = ir::build(&isa, false, 256).expect("build ir");
    let insts = collect_uncovered_sgpr_insts(&program, &[0, 1, 2, 3]);
    assert_eq!(
        insts,
        vec![
            "s_load_dwordx4(s[0:1])".to_string(),
            "s_add_u32(s8<-s2,s3)".to_string(),
            "s_add_u32(s9<-s2,s3)".to_string(),
        ]
    );
    // Empty uncovered slice returns immediately with no entries.
    assert!(collect_uncovered_sgpr_insts(&program, &[]).is_empty());
}

#[test]
fn collect_uncovered_sgpr_insts_caps_at_six_and_handles_rmw_sop() {
    // 7 distinct scalar ops reading different uncovered entry SGPRs s0..s6, plus RMW s_addk_i32 s7.
    let mut words = Vec::new();
    for s in 0u32..7 {
        words.push(0xBE80_0300 | ((s + 16) << 16) | s); // s_mov_b32 s(16+s), s(s)
    }
    words.push(0xB787_0004); // s_addk_i32 s7, 4
    words.push(S_ENDPGM);
    let mut isa = Vec::with_capacity(words.len() * 4);
    for w in words {
        isa.extend_from_slice(&w.to_le_bytes());
    }
    let insts = collect_uncovered_sgpr_insts_from_isa(&isa, &[0, 1, 2, 3, 4, 5, 6, 7])
        .expect("decode and analyze");
    assert_eq!(insts.len(), MAX_FSSM_DIAG_INSTS);
    assert_eq!(insts[0], "s_mov_b32(s16<-s0)");
    assert_eq!(insts[5], "s_mov_b32(s21<-s5)");

    let rmw_insts = collect_uncovered_sgpr_insts_from_isa(&isa, &[7]).expect("decode rmw");
    assert_eq!(rmw_insts, vec!["s_addk_i32(s7<-s7)".to_string()]);
}

#[test]
fn collect_uncovered_sgpr_insts_resolves_phi_propagated_reads() {
    // Diamond CFG where entry s0 flows untouched along one branch and is
    // overwritten on the other, so the merge read sees a phi(1, entry s0):
    // [0] s_cbranch_scc1 +2  -> [3]
    // [1] s_mov_b32 s0, 1
    // [2] s_branch +1        -> [4]
    // [3] s_nop 0
    // [4] s_add_u32 s3, s0, s0
    // [5] s_endpgm
    let words = [
        0xBF85_0002u32,
        0xBE80_0300 | 0x81,
        0xBF82_0001u32,
        S_NOP_0,
        0x8000_0000 | (3 << 16),
        S_ENDPGM,
    ];
    let mut isa = Vec::with_capacity(words.len() * 4);
    for w in words {
        isa.extend_from_slice(&w.to_le_bytes());
    }
    let insts = collect_uncovered_sgpr_insts_from_isa(&isa, &[0]).expect("decode phi cfg");
    assert_eq!(insts, vec!["s_add_u32(s3<-s0)".to_string()]);
}

#[test]
fn extract_fssm_ext_diag_enforces_isa_exclusion_and_bounds() {
    let code_off = 0x130usize;
    let code_size = 0x08usize;
    let code_end = code_off + code_size;
    let t1_cnt = 3u32;
    let ud_off = code_end + (t1_cnt as usize) * FSSM_USER_DATA_ENTRY_BYTES;
    let mut raw = vec![0u8; ud_off + 20];
    raw[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
    raw[0xC8..0xCC].copy_from_slice(&(code_size as u32).to_le_bytes());
    raw[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
    raw[0xF0..0xF4].copy_from_slice(&(ud_off as u32).to_le_bytes());
    raw[0xF8..0xFC].copy_from_slice(&t1_cnt.to_le_bytes());
    raw[0xFC..0x100].copy_from_slice(&1u32.to_le_bytes());
    for i in 0..12u32 {
        let off = 0x100 + (i as usize) * 4;
        raw[off..off + 4].copy_from_slice(&(0x2000 + i).to_le_bytes());
    }
    // ISA sentinel words inside [code_off, code_end).
    raw[code_off..code_off + 4].copy_from_slice(&0xDEAD_C0DEu32.to_le_bytes());
    raw[code_off + 4..code_end].copy_from_slice(&0xBADC_0DE0u32.to_le_bytes());
    for i in 0..15u32 {
        let off = code_end + (i as usize) * 4;
        raw[off..off + 4].copy_from_slice(&(0x3000 + i).to_le_bytes());
    }

    let hdr = FssmDiagHeader::from_raw(&raw, 9, code_off, code_end);
    let ext = extract_fssm_ext_diag(hdr, &raw);
    assert!(ext.valid_code_range);
    assert_eq!(ext.t1_cnt, 3);
    let h_words: Vec<&str> = ext.hdr_100_130.split(',').collect();
    assert_eq!(h_words.len(), 12);
    assert_eq!(h_words[0], "0x00002000");
    assert_eq!(h_words[11], "0x0000200b");
    let t1_words: Vec<&str> = ext.t1_sample.split(',').collect();
    assert_eq!(ext.t1_skip, 0);
    assert_eq!(t1_words.len(), 15);
    assert_eq!(t1_words[0], "0x00003000");
    assert_eq!(t1_words[14], "0x0000300e");
    assert!(!ext.hdr_100_130.contains("0xdeadc0de"));
    assert!(!ext.t1_sample.contains("0xdeadc0de"));

    // Mismatched code_size suppresses t1_sample and invalidates code range.
    let mut mismatch_raw = raw.clone();
    mismatch_raw[0xC8..0xCC].copy_from_slice(&((code_size + 4) as u32).to_le_bytes());
    let mismatch_ext = extract_fssm_ext_diag(hdr, &mismatch_raw);
    assert!(!mismatch_ext.valid_code_range);
    assert_eq!(mismatch_ext.t1_skip, 0);
    assert!(mismatch_ext.t1_sample.is_empty());

    // code_off == 0x100 yields empty hdr_100_130 and excludes ISA at 0x100.
    let hdr_100 = FssmDiagHeader::from_raw(&raw, 9, 0x100, 0x108);
    let ext_100 = extract_fssm_ext_diag(hdr_100, &raw);
    assert!(ext_100.hdr_100_130.is_empty());
    assert!(!ext_100.valid_code_range);
    assert_eq!(ext_100.t1_skip, 0);
    assert!(ext_100.t1_sample.is_empty());
}

#[test]
fn extract_fssm_ext_diag_skips_leading_code_end_and_caps_at_40_dwords() {
    let code_off = 0x110usize;
    let code_size = 0x08usize;
    let code_end = code_off + code_size;
    let pad_dwords = 4usize;
    let t1_dwords = 45usize;
    let t1_cnt = 10u32;
    let ud_off = code_end + (pad_dwords + t1_dwords) * 4;
    let mut raw = vec![0u8; ud_off + 20];
    raw[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
    raw[0xC8..0xCC].copy_from_slice(&(code_size as u32).to_le_bytes());
    raw[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
    raw[0xF0..0xF4].copy_from_slice(&(ud_off as u32).to_le_bytes());
    raw[0xF8..0xFC].copy_from_slice(&t1_cnt.to_le_bytes());
    raw[0xFC..0x100].copy_from_slice(&1u32.to_le_bytes());
    // ISA sentinel words inside [code_off, code_end).
    raw[code_off..code_off + 4].copy_from_slice(&0xDEAD_C0DEu32.to_le_bytes());
    raw[code_off + 4..code_end].copy_from_slice(&0xBADC_0DE0u32.to_le_bytes());
    // Leading s_code_end padding at code_end.
    for i in 0..pad_dwords {
        let off = code_end + i * 4;
        raw[off..off + 4].copy_from_slice(&S_CODE_END.to_le_bytes());
    }
    // Table 1 payload words (more than 40 dwords), with an embedded s_code_end after non-pad.
    for i in 0..t1_dwords {
        let off = code_end + (pad_dwords + i) * 4;
        let word = if i == 2 {
            S_CODE_END
        } else {
            0x4000 + i as u32
        };
        raw[off..off + 4].copy_from_slice(&word.to_le_bytes());
    }
    // User-data sentinel after ud_off must not leak into t1_sample.
    raw[ud_off..ud_off + 4].copy_from_slice(&0xFEED_FACEu32.to_le_bytes());

    let hdr = FssmDiagHeader::from_raw(&raw, 9, code_off, code_end);
    let ext = extract_fssm_ext_diag(hdr, &raw);
    assert!(ext.valid_code_range);
    assert_eq!(ext.t1_cnt, t1_cnt);
    assert_eq!(ext.t1_skip, pad_dwords);
    let t1_words: Vec<&str> = ext.t1_sample.split(',').collect();
    assert_eq!(t1_words.len(), FSSM_T1_SAMPLE_MAX_DWORDS);
    assert_eq!(FSSM_T1_SAMPLE_MAX_DWORDS, 40);
    assert_eq!(t1_words[0], "0x00004000");
    assert_eq!(t1_words[2], "0xbf9f0000");
    assert_eq!(t1_words[39], "0x00004027");
    assert!(!ext.t1_sample.contains("0xdeadc0de"));
    assert!(!ext.t1_sample.contains("0xbadc0de0"));
    assert!(!ext.t1_sample.contains("0xfeedface"));

    // Padding-only region between code_end and ud_off reports t1_skip and empty t1_sample.
    let mut pad_only = vec![0u8; code_end + 3 * 4 + 20];
    let pad_ud_off = code_end + 3 * 4;
    pad_only[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
    pad_only[0xC8..0xCC].copy_from_slice(&(code_size as u32).to_le_bytes());
    pad_only[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
    pad_only[0xF0..0xF4].copy_from_slice(&(pad_ud_off as u32).to_le_bytes());
    pad_only[0xF8..0xFC].copy_from_slice(&2u32.to_le_bytes());
    pad_only[0xFC..0x100].copy_from_slice(&1u32.to_le_bytes());
    for i in 0..3usize {
        let off = code_end + i * 4;
        pad_only[off..off + 4].copy_from_slice(&S_CODE_END.to_le_bytes());
    }
    pad_only[pad_ud_off..pad_ud_off + 4].copy_from_slice(&0x9999_0001u32.to_le_bytes());
    let pad_hdr = FssmDiagHeader::from_raw(&pad_only, 4, code_off, code_end);
    let pad_ext = extract_fssm_ext_diag(pad_hdr, &pad_only);
    assert_eq!(pad_ext.t1_skip, 3);
    assert!(pad_ext.t1_sample.is_empty());

    // Small t1_cnt=1 with 2 leading s_code_end dwords still yields all 5 record dwords.
    let mut small_raw = vec![0u8; code_end + (2 + 5) * 4 + 20];
    let small_ud_off = code_end + (2 + 5) * 4;
    small_raw[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
    small_raw[0xC8..0xCC].copy_from_slice(&(code_size as u32).to_le_bytes());
    small_raw[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
    small_raw[0xF0..0xF4].copy_from_slice(&(small_ud_off as u32).to_le_bytes());
    small_raw[0xF8..0xFC].copy_from_slice(&1u32.to_le_bytes());
    small_raw[0xFC..0x100].copy_from_slice(&1u32.to_le_bytes());
    small_raw[code_end..code_end + 4].copy_from_slice(&S_CODE_END.to_le_bytes());
    small_raw[code_end + 4..code_end + 8].copy_from_slice(&S_CODE_END.to_le_bytes());
    for i in 0..5u32 {
        let off = code_end + (2 + i as usize) * 4;
        small_raw[off..off + 4].copy_from_slice(&(0x5000 + i).to_le_bytes());
    }
    let small_hdr = FssmDiagHeader::from_raw(&small_raw, 4, code_off, code_end);
    let small_ext = extract_fssm_ext_diag(small_hdr, &small_raw);
    assert_eq!(small_ext.t1_skip, 2);
    assert_eq!(
        small_ext.t1_sample,
        "0x00005000,0x00005001,0x00005002,0x00005003,0x00005004"
    );
}

#[test]
fn swappc_inplace_ssa_values_are_distinct_and_skip_reason_is_reported() {
    let s_swappc = |dst: u32, src: u32| -> u32 { 0xBE80_2100 | (dst << 16) | src };
    let v_mov_sgpr = |vdst: u32, ssrc: u32| -> u32 { 0x7E00_0200 | (vdst << 17) | ssrc };
    let to_bytes = |words: &[u32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(words.len() * 4);
        for &w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    };

    // 1. Canonical in-place `s_swappc_b64 s[4:5], s[4:5]` reads entry SSA
    //    values for s4/s5 and writes distinct fresh SSA values.
    let isa_ok = to_bytes(&[s_swappc(4, 4), S_ENDPGM]);
    let decoded_ok = gfx10::decode(&isa_ok).expect("decode inplace swappc");
    let program_ok = ir::build(&isa_ok, false, 256).expect("build ir");
    let inst = &program_ok.blocks[0].insts[0];
    assert_eq!(inst.name(), "s_swappc_b64");
    assert_eq!(inst.reads.len(), 2);
    assert_eq!(inst.writes.len(), 2);
    let src_lo = inst.read(Reg::S(4)).expect("src s4");
    let src_hi = inst.read(Reg::S(5)).expect("src s5");
    let dst_lo = inst.write(Reg::S(4)).expect("dst s4");
    let dst_hi = inst.write(Reg::S(5)).expect("dst s5");
    assert!(program_ok.inputs.contains(&(Reg::S(4), src_lo)));
    assert!(program_ok.inputs.contains(&(Reg::S(5), src_hi)));
    assert_ne!(dst_lo, src_lo);
    assert_ne!(dst_lo, src_hi);
    assert_ne!(dst_hi, src_lo);
    assert_ne!(dst_hi, src_hi);
    assert_ne!(dst_lo, dst_hi);
    assert_eq!(
        collect_elidable_vs_prolog_swappcs(
            &program_ok,
            &decoded_ok,
            isa_ok.len(),
            ShaderStage::Vertex
        ),
        (vec![0], None)
    );
    // Non-vertex with `s_swappc_b64` reports `non_vertex`.
    assert_eq!(
        collect_elidable_vs_prolog_swappcs(
            &program_ok,
            &decoded_ok,
            isa_ok.len(),
            ShaderStage::Fragment
        ),
        (Vec::new(), Some("non_vertex"))
    );

    // 2. Post-call read of s4 reports `live_dst`.
    let isa_live = to_bytes(&[s_swappc(4, 4), v_mov_sgpr(1, 4), S_ENDPGM]);
    let decoded_live = gfx10::decode(&isa_live).expect("decode live_dst");
    let program_live = ir::build(&isa_live, false, 256).expect("build ir live_dst");
    assert_eq!(
        collect_elidable_vs_prolog_swappcs(
            &program_live,
            &decoded_live,
            isa_live.len(),
            ShaderStage::Vertex
        ),
        (Vec::new(), Some("live_dst"))
    );

    // 3. Reused entry source s4 with disjoint dst reports `reused_src`.
    let isa_reused = to_bytes(&[s_swappc(30, 4), v_mov_sgpr(1, 4), S_ENDPGM]);
    let decoded_reused = gfx10::decode(&isa_reused).expect("decode reused_src");
    let program_reused = ir::build(&isa_reused, false, 256).expect("build ir reused_src");
    assert_eq!(
        collect_elidable_vs_prolog_swappcs(
            &program_reused,
            &decoded_reused,
            isa_reused.len(),
            ShaderStage::Vertex
        ),
        (Vec::new(), Some("reused_src"))
    );

    // 4. Shader without `s_swappc_b64` returns `(vec![], None)` on any stage.
    let isa_plain = to_bytes(&[S_ENDPGM]);
    let decoded_plain = gfx10::decode(&isa_plain).expect("decode plain");
    let program_plain = ir::build(&isa_plain, false, 256).expect("build ir plain");
    assert_eq!(
        collect_elidable_vs_prolog_swappcs(
            &program_plain,
            &decoded_plain,
            isa_plain.len(),
            ShaderStage::Fragment
        ),
        (Vec::new(), None)
    );

    // 5. Additional skip reasons: outside_entry_block, entry_has_preds,
    //    after_control_flow, non_4byte_or_oob, odd_or_special_sgpr,
    //    non_entry_src, dup_dst.
    let isa_outside = to_bytes(&[0xBF85_0001, S_NOP_0, s_swappc(4, 4), S_ENDPGM]);
    let dec_outside = gfx10::decode(&isa_outside).expect("decode outside");
    let prog_outside = ir::build(&isa_outside, false, 256).expect("ir outside");
    assert_eq!(
        collect_elidable_vs_prolog_swappcs(
            &prog_outside,
            &dec_outside,
            isa_outside.len(),
            ShaderStage::Vertex
        ),
        (Vec::new(), Some("outside_entry_block"))
    );

    let mut prog_entry_pred = ir::build(&isa_ok, false, 256).expect("ir entry pred");
    prog_entry_pred.blocks[0].preds.push(0);
    assert_eq!(
        collect_elidable_vs_prolog_swappcs(
            &prog_entry_pred,
            &decoded_ok,
            isa_ok.len(),
            ShaderStage::Vertex
        ),
        (Vec::new(), Some("entry_has_preds"))
    );

    let isa_lit = to_bytes(&[s_swappc(30, 255), 0x1234_5678, S_ENDPGM]);
    let dec_lit = gfx10::decode(&isa_lit).expect("decode lit");
    let prog_lit = ir::build(&isa_lit, false, 256).expect("ir lit");
    assert_eq!(
        collect_elidable_vs_prolog_swappcs(&prog_lit, &dec_lit, isa_lit.len(), ShaderStage::Vertex),
        (Vec::new(), Some("non_4byte_or_oob"))
    );

    let isa_odd = to_bytes(&[s_swappc(30, 5), S_ENDPGM]);
    let dec_odd = gfx10::decode(&isa_odd).expect("decode odd");
    let prog_odd = ir::build(&isa_odd, false, 256).expect("ir odd");
    assert_eq!(
        collect_elidable_vs_prolog_swappcs(&prog_odd, &dec_odd, isa_odd.len(), ShaderStage::Vertex),
        (Vec::new(), Some("odd_or_special_sgpr"))
    );

    let isa_non_entry = to_bytes(&[
        0xBE80_0300 | (4 << 16) | 0x80,
        0xBE80_0300 | (5 << 16) | 0x80,
        s_swappc(30, 4),
        S_ENDPGM,
    ]);
    let dec_non_entry = gfx10::decode(&isa_non_entry).expect("decode non_entry");
    let prog_non_entry = ir::build(&isa_non_entry, false, 256).expect("ir non_entry");
    assert_eq!(
        collect_elidable_vs_prolog_swappcs(
            &prog_non_entry,
            &dec_non_entry,
            isa_non_entry.len(),
            ShaderStage::Vertex
        ),
        (Vec::new(), Some("non_entry_src"))
    );

    let isa_dup_dst = to_bytes(&[s_swappc(30, 4), s_swappc(30, 6), S_ENDPGM]);
    let dec_dup_dst = gfx10::decode(&isa_dup_dst).expect("decode dup_dst");
    let prog_dup_dst = ir::build(&isa_dup_dst, false, 256).expect("ir dup_dst");
    assert_eq!(
        collect_elidable_vs_prolog_swappcs(
            &prog_dup_dst,
            &dec_dup_dst,
            isa_dup_dst.len(),
            ShaderStage::Vertex
        ),
        (Vec::new(), Some("dup_dst"))
    );
}

#[test]
fn prim_mask_rejects_unverified_decoded_word_and_reports_prim_skip() {
    let to_bytes = |words: &[u32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(words.len() * 4);
        for &w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    };
    let s_mov = |dst: u32, src: u32| -> u32 { 0xBE80_0300 | (dst << 16) | src };

    let none_covered = [false; FIRST_SPECIAL_SGPR as usize];

    // 1. Valid `s_mov_b32 m0, s9` elided when `decoded` matches at offset 0.
    let isa_direct = to_bytes(&[s_mov(M0_SGPR as u32, 9), S_ENDPGM]);
    let dec_direct = gfx10::decode(&isa_direct).expect("decode direct");
    let prog_direct = ir::build(&isa_direct, false, 256).expect("ir direct");
    let reads_ok = collect_real_source_reads_inner(
        &prog_direct,
        &dec_direct,
        isa_direct.len(),
        ShaderStage::Fragment,
        &[],
        &none_covered,
    );
    assert_eq!(reads_ok.prim_mask_m0_inits, vec![0]);
    assert!(reads_ok.sgprs.is_empty());
    assert!(reads_ok.prim_skips.is_empty());

    // 2. Same IR but empty `decoded` slice (simulating a synthetic unspill move)
    //    must fail closed and report `prim_skip=unverified_word`.
    let reads_unverified = collect_real_source_reads_inner(
        &prog_direct,
        &[],
        isa_direct.len(),
        ShaderStage::Fragment,
        &[],
        &none_covered,
    );
    assert!(reads_unverified.prim_mask_m0_inits.is_empty());
    assert!(reads_unverified.sgprs.contains(&9));
    assert_eq!(
        reads_unverified.prim_skips.get(&9).map(String::as_str),
        Some("unverified_word")
    );

    // 3. Dead `s_mov_b32 s2, s9` with no consumers reports `no_m0_consumer`.
    let isa_dead = to_bytes(&[s_mov(2, 9), S_ENDPGM]);
    let dec_dead = gfx10::decode(&isa_dead).expect("decode dead");
    let prog_dead = ir::build(&isa_dead, false, 256).expect("ir dead");
    let reads_dead = collect_real_source_reads_inner(
        &prog_dead,
        &dec_dead,
        isa_dead.len(),
        ShaderStage::Fragment,
        &[],
        &none_covered,
    );
    assert!(reads_dead.prim_mask_m0_inits.is_empty());
    assert!(reads_dead.sgprs.contains(&9));
    assert_eq!(
        reads_dead.prim_skips.get(&9).map(String::as_str),
        Some("no_m0_consumer")
    );

    // 4. Phi-cycle copy chain (`s2` cycles through `s3 -> s2` in a loop
    //    while also feeding `m0`) must fail closed and report `prim_skip=phi_cycle`.
    let isa_loop = to_bytes(&[
        s_mov(2, 9),   // [0] entry s9 -> s2
        s_mov(124, 2), // [1] loop header: s_mov_b32 m0, s2
        s_mov(3, 2),   // [2] s_mov_b32 s3, s2
        s_mov(2, 3),   // [3] s_mov_b32 s2, s3 (back-edge value for s2 phi)
        0xBF89_FFFC,   // [4] s_cbranch_execnz -4 -> [1]
        S_ENDPGM,      // [5]
    ]);
    let dec_loop = gfx10::decode(&isa_loop).expect("decode loop");
    let prog_loop = ir::build(&isa_loop, false, 256).expect("ir loop");
    let reads_loop = collect_real_source_reads_inner(
        &prog_loop,
        &dec_loop,
        isa_loop.len(),
        ShaderStage::Fragment,
        &[],
        &none_covered,
    );
    assert!(reads_loop.sgprs.contains(&9));
    assert_eq!(
        reads_loop.prim_skips.get(&9).map(String::as_str),
        Some("phi_cycle")
    );
}

#[test]
fn sanitize_diag_error_collapses_scrubs_and_caps() {
    assert_eq!(
        sanitize_diag_error("  bad\top\r\n   at  a/b\\c  "),
        "bad op at a_b_c"
    );
    let long = format!("prefix {} suffix", "x".repeat(96));
    let sanitized = sanitize_diag_error(&long);
    assert_eq!(sanitized.len(), MAX_FSSM_DIAG_ERR_CHARS);
    assert!(!sanitized.contains('\n'));
    assert!(!sanitized.contains('/'));
    assert!(!sanitized.contains('\\'));
    assert_eq!(sanitize_diag_error("e\u{00e9}f"), "e?f");
    assert_eq!(sanitize_diag_error("   \n\t  "), "");
}

#[test]
fn format_fssm_io_from_builders_reports_w32_err_and_w64_ok() {
    // v_add_nc_u32 v3, v2, v1 ; s_endpgm
    let isa: Vec<u8> = [0x4A06_0302u32, S_ENDPGM]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let decoded = gfx10::decode(&isa).expect("decode");
    let covered = [false; FIRST_SPECIAL_SGPR as usize];
    let summary =
        format_fssm_io_from_builders(isa.len(), &decoded, &covered, Err("line1\n  line2"), || {
            ir::build(&isa, true, 256)
        });
    assert_eq!(
        summary,
        "w32=err(line1 line2),w64=ok(vgprs=[v1,v2],sgprs=[],lds=false)"
    );

    let both_err =
        format_fssm_io_from_builders(isa.len(), &decoded, &covered, Err("w32\tfail"), || {
            Err::<ir::Program, _>("w64\nfail")
        });
    assert_eq!(both_err, "w32=err(w32 fail),w64=err(w64 fail)");
}

#[test]
fn detect_wave64_classifies_mask_ops() {
    let decode_words = |words: &[u32]| {
        let bytes: Vec<u8> = words.iter().copied().flat_map(u32::to_le_bytes).collect();
        gfx10::decode(&bytes).expect("decode")
    };
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| {
        0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    };
    let sopc = |op: u32, ssrc0: u32, ssrc1: u32| 0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0;

    // Pure Wave64 mask ops -> Ok(true).
    assert!(matches!(
        detect_wave64(&decode_words(&[
            sop1(0x24, 0, 0x6A), // s_and_saveexec_b64 s[0:1], vcc
            S_ENDPGM,
        ])),
        Ok(true)
    ));
    assert!(matches!(
        detect_wave64(&decode_words(&[
            sop1(0x04, 0x7E, 0x6A), // s_mov_b64 exec, vcc
            S_ENDPGM,
        ])),
        Ok(true)
    ));
    assert!(matches!(
        detect_wave64(&decode_words(&[
            sop2(0x15, 0x6A, 0x7E, 0), // s_andn2_b64 vcc, exec, s[0:1]
            S_ENDPGM,
        ])),
        Ok(true)
    ));
    assert!(matches!(
        detect_wave64(&decode_words(&[
            sop1(0x10, 0, 0x6A), // s_bcnt1_i32_b64 s0, vcc
            S_ENDPGM,
        ])),
        Ok(true)
    ));
    assert!(matches!(
        detect_wave64(&decode_words(&[
            sop1(0x0A, 0, 0), // s_wqm_b64 s[0:1], s[0:1]
            S_ENDPGM,
        ])),
        Ok(true)
    ));
    assert!(matches!(
        detect_wave64(&decode_words(&[
            sop1(0x3A, 0, 0), // s_andn2_wrexec_b64 s[0:1], s[0:1]
            S_ENDPGM,
        ])),
        Ok(true)
    ));

    // Split Wave64 exec (exec_lo + exec_hi) -> Ok(true).
    assert!(matches!(
        detect_wave64(&decode_words(&[
            sop1(0x03, 0x7E, 0), // s_mov_b32 exec_lo, s0
            sop1(0x03, 0x7F, 1), // s_mov_b32 exec_hi, s1
            S_ENDPGM,
        ])),
        Ok(true)
    ));

    // Strong Wave64 + 32-bit low-half op -> Ok(true).
    assert!(matches!(
        detect_wave64(&decode_words(&[
            sop1(0x24, 0, 0x6A),    // s_and_saveexec_b64 s[0:1], vcc
            sop1(0x1D, 0x7E, 0x80), // s_bitset1_b32 exec_lo, 0
            S_ENDPGM,
        ])),
        Ok(true)
    ));

    // Non-_b64 2-dword SALU ops (_u64 / _i64) on vcc/exec -> Ok(true).
    assert!(matches!(
        detect_wave64(&decode_words(&[
            sopc(0x12, 0x6A, 0), // s_cmp_eq_u64 vcc, s[0:1]
            S_ENDPGM,
        ])),
        Ok(true)
    ));
    assert!(matches!(
        detect_wave64(&decode_words(&[
            sop2(0x23, 0x6A, 0, 2), // s_ashr_i64 vcc, s[0:1], s2
            S_ENDPGM,
        ])),
        Ok(true)
    ));

    // `vcc_hi` (107) is an ordinary scratch SGPR in Wave32 (gfx10-spv Ty::U32),
    // so it must NOT trigger Wave64 or conflict with Wave32-only saveexec_b32.
    assert!(matches!(
        detect_wave64(&decode_words(&[
            sop1(0x03, 0x6B, 0), // s_mov_b32 vcc_hi, s0
            S_ENDPGM,
        ])),
        Ok(false)
    ));
    assert!(matches!(
        detect_wave64(&decode_words(&[
            sop1(0x3C, 4, 0x7E), // s_and_saveexec_b32 s4, exec_lo
            sop1(0x03, 0x6B, 0), // s_mov_b32 vcc_hi, s0
            S_ENDPGM,
        ])),
        Ok(false)
    ));

    // VALU v_readlane_b32 / v_writelane_b32 referencing exec_hi (127) -> Ok(true).
    assert!(matches!(
        detect_wave64(&decode_words(&[
            0xD760_007F, // v_readlane_b32 exec_hi, v0, s0 (w0)
            0x0000_0100, // (w1)
            S_ENDPGM,
        ])),
        Ok(true)
    ));
    assert!(matches!(
        detect_wave64(&decode_words(&[
            0xD761_0000, // v_writelane_b32 v0, exec_hi, s0 (w0)
            0x0000_007F, // (w1)
            S_ENDPGM,
        ])),
        Ok(true)
    ));

    // Pure Wave32 mask ops -> Ok(false).
    assert!(matches!(
        detect_wave64(&decode_words(&[
            sop1(0x3C, 0, 0x7E), // s_and_saveexec_b32 s0, exec_lo
            S_ENDPGM,
        ])),
        Ok(false)
    ));
    assert!(matches!(
        detect_wave64(&decode_words(&[
            sop1(0x03, 0x7E, 0x6A), // s_mov_b32 exec_lo, vcc_lo
            S_ENDPGM,
        ])),
        Ok(false)
    ));
    assert!(matches!(
        detect_wave64(&decode_words(&[
            sop2(0x0E, 0x6A, 0x7E, 0), // s_and_b32 vcc_lo, exec_lo, s0
            S_ENDPGM,
        ])),
        Ok(false)
    ));
    assert!(matches!(
        detect_wave64(&decode_words(&[
            sop1(0x09, 0, 0), // s_wqm_b32 s0, s0
            S_ENDPGM,
        ])),
        Ok(false)
    ));

    // Wave32 strong + *_b64 lane-mask op (gfx10-spv Wave32 form) -> Ok(false).
    assert!(matches!(
        detect_wave64(&decode_words(&[
            sop1(0x3C, 0, 0x7E),    // s_and_saveexec_b32 s0, exec_lo
            sop2(0x0F, 0x6A, 0, 2), // s_and_b64 vcc, s[0:1], s[2:3]
            S_ENDPGM,
        ])),
        Ok(false)
    ));

    // Wave32-only saveexec_b32 resolves name-only saveexec_b64 mix to Wave32 (matching gfx10-spv).
    assert!(matches!(
        detect_wave64(&decode_words(&[
            sop1(0x24, 0, 0x6A), // s_and_saveexec_b64 s[0:1], vcc
            sop1(0x3C, 4, 0x7E), // s_and_saveexec_b32 s4, exec_lo
            S_ENDPGM,
        ])),
        Ok(false)
    ));

    // Explicit hi-half register (exec_hi) contradicting Wave32-only saveexec_b32 -> Err(Unsupported).
    assert!(matches!(
        detect_wave64(&decode_words(&[
            sop1(0x3C, 4, 0x7E), // s_and_saveexec_b32 s4, exec_lo
            sop1(0x03, 0x7F, 0), // s_mov_b32 exec_hi, s0
            S_ENDPGM,
        ])),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM shader mixes hi-half Wave64 mask registers with Wave32-only mask operations"
        ))
    ));

    // Ambiguous pair _b64 + low-half _b32 without strong indicator -> Err(Unsupported).
    assert!(matches!(
        detect_wave64(&decode_words(&[
            sop2(0x0F, 0x6A, 0, 2), // s_and_b64 vcc, s[0:1], s[2:3]
            sop1(0x03, 0x7E, 0),    // s_mov_b32 exec_lo, s0
            S_ENDPGM,
        ])),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM shader mixes 32-bit and 64-bit mask operations without unambiguous wave width"
        ))
    ));

    // SOPP s_cbranch_execz alone is wave-width-neutral -> Ok(false).
    assert!(matches!(
        detect_wave64(&decode_words(&[
            0xBF88_0001, // s_cbranch_execz +1 -> S_ENDPGM
            S_NOP_0,
            S_ENDPGM,
        ])),
        Ok(false)
    ));

    // Straight-line / non-mask _b64 or _b32 ops -> Ok(false).
    assert!(matches!(
        detect_wave64(&decode_words(&[
            0x4A06_0302u32,   // v_add_nc_u32 v3, v2, v1
            sop1(0x04, 0, 2), // s_mov_b64 s[0:1], s[2:3]
            sop1(0x03, 4, 5), // s_mov_b32 s4, s5
            S_ENDPGM,
        ])),
        Ok(false)
    ));
}

#[test]
fn vertex_nobc_fssm_emits_op_fnegate_on_pos0_y() {
    use std::io::Write as _;
    use std::process::{Command, Stdio};

    use flate2::Compression;
    use flate2::write::ZlibEncoder;

    use crate::dxbc::parse_dxbc_container;
    use crate::shader::SPIRV_MAGIC;

    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let exp_pos0_done = |v0: u32, v1: u32, v2: u32, v3: u32| {
        let w0 = 0xF800_0000 | (1 << 11) | (12 << 4) | 0xF;
        let w1 = (v3 << 24) | (v2 << 16) | (v1 << 8) | v0;
        [w0, w1]
    };
    let words_to_bytes = |words: &[u32]| {
        let mut out = Vec::with_capacity(words.len() * 4);
        for &w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    };

    // Four distinct inline float constants so pos0.y (0.5) is unambiguous.
    let mut isa_words = vec![
        vop1(1, 1, 0x80), // v_mov_b32 v1, 0.0
        vop1(1, 2, 0xF0), // v_mov_b32 v2, 0.5
        vop1(1, 3, 0xF2), // v_mov_b32 v3, 1.0
        vop1(1, 4, 0xF4), // v_mov_b32 v4, 2.0
    ];
    isa_words.extend_from_slice(&exp_pos0_done(1, 2, 3, 4));
    isa_words.push(S_ENDPGM);
    isa_words.push(S_CODE_END);

    let isa = words_to_bytes(&isa_words);
    let code_off = FSSM_MIN_HEADER_BYTES;
    let code_size = isa.len();
    let code_end = code_off + code_size;
    let mut fssm = vec![0u8; code_end];
    fssm[0x00..0x04].copy_from_slice(&FSSM_MAGIC);
    fssm[0x04..0x08].copy_from_slice(&FSSM_VERSION.to_le_bytes());
    fssm[0x08..0x0C].copy_from_slice(&((code_end - 16) as u32).to_le_bytes());
    fssm[0x10..0x14].copy_from_slice(&3u32.to_le_bytes());
    fssm[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
    fssm[0xC8..0xCC].copy_from_slice(&(code_size as u32).to_le_bytes());
    fssm[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
    fssm[code_off..code_end].copy_from_slice(&isa);

    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&fssm).expect("zlib write");
    let compressed = enc.finish().expect("zlib finish");

    let mut xbch = vec![0u8; XBCH_HEADER_BYTES + compressed.len()];
    xbch[0x00..0x04].copy_from_slice(&XBCH_MAGIC);
    xbch[0x04..0x08].copy_from_slice(&XBCH_VERSION.to_le_bytes());
    xbch[0x08..0x0C].copy_from_slice(&(compressed.len() as u32).to_le_bytes());
    xbch[0x10..0x14].copy_from_slice(&(fssm.len() as u32).to_le_bytes());
    xbch[XBCH_HEADER_BYTES..].copy_from_slice(&compressed);

    let program_version = (1u32 << 16) | (6u32 << 4); // VS 6.0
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

    // Minimal OSG1 declaring SV_Position (sysval=1, float=3, reg=0, mask=0xF).
    let name = b"SV_Position\0";
    let mut osg1 = Vec::new();
    osg1.extend_from_slice(&1u32.to_le_bytes());
    osg1.extend_from_slice(&8u32.to_le_bytes());
    let name_off = 8 + 32;
    osg1.extend_from_slice(&0u32.to_le_bytes()); // stream
    osg1.extend_from_slice(&(name_off as u32).to_le_bytes());
    osg1.extend_from_slice(&0u32.to_le_bytes()); // semantic_index
    osg1.extend_from_slice(&1u32.to_le_bytes()); // SV_Position
    osg1.extend_from_slice(&3u32.to_le_bytes()); // float
    osg1.extend_from_slice(&0u32.to_le_bytes()); // register
    osg1.push(0xF); // mask
    osg1.push(0xF); // rw_mask
    osg1.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
    osg1.extend_from_slice(name);
    while osg1.len() % 4 != 0 {
        osg1.push(0);
    }

    let chunks: [(&[u8; 4], &[u8]); 2] = [(b"OSG1", &osg1), (b"DXIL", &dxil)];
    let header_len = 32 + 4 * chunks.len();
    let mut body = Vec::new();
    let mut offsets = Vec::new();
    for (fourcc, payload) in chunks {
        offsets.push((header_len + body.len()) as u32);
        body.extend_from_slice(fourcc);
        body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        body.extend_from_slice(payload);
    }
    let mut dxbc = Vec::with_capacity(header_len + body.len());
    dxbc.extend_from_slice(b"DXBC");
    dxbc.extend_from_slice(&[0u8; 16]);
    dxbc.extend_from_slice(&1u32.to_le_bytes());
    dxbc.extend_from_slice(&((header_len + body.len()) as u32).to_le_bytes());
    dxbc.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    for off in offsets {
        dxbc.extend_from_slice(&off.to_le_bytes());
    }
    dxbc.extend_from_slice(&body);

    let container = parse_dxbc_container(&dxbc).expect("parse minimal VS DXBC");
    let spv = compile_nobc_fssm_to_spirv(&container, &dxil, ShaderStage::Vertex, None)
        .expect("compile minimal VS");
    assert!(spv.len() >= 5, "SPIR-V header truncated");
    assert_eq!(spv[0], SPIRV_MAGIC);

    // Parse SPIR-V instructions to prove OpFNegate (127) negates pos0.y (0.5f32)
    // and feeds constituent 1 of the OpCompositeConstruct (80) stored to the
    // BuiltIn Position output variable, while x/z/w remain unnegated.
    const OP_CONSTANT: u32 = 43;
    const OP_STORE: u32 = 62;
    const OP_DECORATE: u32 = 71;
    const OP_COMPOSITE_CONSTRUCT: u32 = 80;
    const OP_COPY_OBJECT: u32 = 83;
    const OP_BITCAST: u32 = 124;
    const OP_FNEGATE: u32 = 127;
    const DECORATION_BUILTIN: u32 = 11;
    const BUILTIN_POSITION: u32 = 0;

    let mut position_var: Option<u32> = None;
    let mut scalar_consts: HashMap<u32, u32> = HashMap::new();
    let mut passthrough_src: HashMap<u32, u32> = HashMap::new();
    let mut fnegate_src: HashMap<u32, u32> = HashMap::new();
    let mut composites: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut position_store_val: Option<u32> = None;

    let mut idx = 5;
    while idx < spv.len() {
        let wc = (spv[idx] >> 16) as usize;
        let op = spv[idx] & 0xFFFF;
        assert!(wc >= 1 && idx + wc <= spv.len(), "malformed SPIR-V inst");
        let ops = &spv[idx + 1..idx + wc];
        match op {
            OP_DECORATE if ops.len() >= 3 && ops[1] == DECORATION_BUILTIN => {
                if ops[2] == BUILTIN_POSITION {
                    position_var = Some(ops[0]);
                }
            }
            OP_CONSTANT if ops.len() == 3 => {
                scalar_consts.insert(ops[1], ops[2]);
            }
            OP_COPY_OBJECT | OP_BITCAST if ops.len() == 3 => {
                passthrough_src.insert(ops[1], ops[2]);
            }
            OP_FNEGATE if ops.len() == 3 => {
                fnegate_src.insert(ops[1], ops[2]);
            }
            OP_COMPOSITE_CONSTRUCT if ops.len() >= 2 => {
                composites.insert(ops[1], ops[2..].to_vec());
            }
            OP_STORE if ops.len() >= 2 => {
                if Some(ops[0]) == position_var {
                    position_store_val = Some(ops[1]);
                }
            }
            _ => {}
        }
        idx += wc;
    }

    let resolve_const = |mut id: u32| -> Option<u32> {
        for _ in 0..8 {
            if let Some(&bits) = scalar_consts.get(&id) {
                return Some(bits);
            }
            if let Some(&src) = passthrough_src.get(&id) {
                id = src;
            } else {
                break;
            }
        }
        None
    };

    let pos_var = position_var.expect("missing BuiltIn Position variable");
    assert!(
        position_store_val.is_some(),
        "missing OpStore to Position ({pos_var})"
    );
    let pos_vec_id = position_store_val.unwrap();
    let comps = composites
        .get(&pos_vec_id)
        .expect("Position store value must come from OpCompositeConstruct");
    assert_eq!(comps.len(), 4, "gl_Position must have 4 components");

    assert_eq!(
        resolve_const(comps[0]),
        Some(0.0f32.to_bits()),
        "pos0.x must stay 0.0"
    );
    assert_eq!(
        resolve_const(comps[2]),
        Some(1.0f32.to_bits()),
        "pos0.z must stay 1.0"
    );
    assert_eq!(
        resolve_const(comps[3]),
        Some(2.0f32.to_bits()),
        "pos0.w must stay 2.0"
    );

    let y_src = fnegate_src
        .get(&comps[1])
        .copied()
        .expect("pos0.y must come from OpFNegate (opcode 127)");
    assert_eq!(
        resolve_const(y_src),
        Some(0.5f32.to_bits()),
        "OpFNegate operand for pos0.y must be 0.5f32"
    );

    // Optional Khronos validator check when spirv-val is installed locally.
    if let Ok(mut child) = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        let bytes = words_to_bytes(&spv);
        child
            .stdin
            .take()
            .expect("stdin")
            .write_all(&bytes)
            .expect("write spirv bytes");
        let out = child.wait_with_output().expect("wait spirv-val");
        assert!(
            out.status.success(),
            "spirv-val failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn fold_helpers_handle_gfx10_edge_cases() {
    assert_eq!(fold_s_bfm_b32(0, 0), 0);
    assert_eq!(fold_s_bfm_b32(0, 17), 0);
    assert_eq!(fold_s_bfm_b32(32, 0), 0, "width is masked by & 31");
    assert_eq!(fold_s_bfm_b32(4, 28), 0xF000_0000);
    assert_eq!(fold_s_bfm_b32(31, 1), 0xFFFF_FFFE);
    assert_eq!(fold_s_bfm_b32(3, 32 + 26), 0x1C00_0000);

    // s_bfe_u32 / s_bfe_i32: src1[4:0] = offset, src1[22:16] = width (0..=127)
    assert_eq!(fold_s_bfe(0x1234_5678, 16, false), 0, "width == 0");
    assert_eq!(fold_s_bfe(0x1234_5678, 16, true), 0, "width == 0");
    assert_eq!(fold_s_bfe(0x1234_5678, (8 << 16) | 0, false), 0x78);
    assert_eq!(fold_s_bfe(0x1234_5678, (32 << 16) | 0, false), 0x1234_5678);
    assert_eq!(fold_s_bfe(0x1234_5678, (8 << 16) | 28, false), 0x1);
    assert_eq!(fold_s_bfe(0xFFFF_FFFF, (127 << 16) | 31, false), 0x1);
    assert_eq!(fold_s_bfe(0x0000_0080, (8 << 16) | 0, true), 0xFFFF_FF80);
    assert_eq!(fold_s_bfe(0x8000_0000, (16 << 16) | 31, true), 0xFFFF_FFFF);

    let a = 0xF0F0_00FFu32;
    let b = 0x0FF0_0F0Fu32;
    for suffix in ["b32", "b64"] {
        assert_eq!(
            fold_scalar_bitwise_u32(&format!("s_and_{suffix}"), a, b),
            Some(a & b)
        );
        assert_eq!(
            fold_scalar_bitwise_u32(&format!("s_or_{suffix}"), a, b),
            Some(a | b)
        );
        assert_eq!(
            fold_scalar_bitwise_u32(&format!("s_xor_{suffix}"), a, b),
            Some(a ^ b)
        );
        assert_eq!(
            fold_scalar_bitwise_u32(&format!("s_andn2_{suffix}"), a, b),
            Some(a & !b)
        );
        assert_eq!(
            fold_scalar_bitwise_u32(&format!("s_orn2_{suffix}"), a, b),
            Some(a | !b)
        );
        assert_eq!(
            fold_scalar_bitwise_u32(&format!("s_nand_{suffix}"), a, b),
            Some(!(a & b))
        );
        assert_eq!(
            fold_scalar_bitwise_u32(&format!("s_nor_{suffix}"), a, b),
            Some(!(a | b))
        );
        assert_eq!(
            fold_scalar_bitwise_u32(&format!("s_xnor_{suffix}"), a, b),
            Some(!(a ^ b))
        );
    }
}

#[test]
fn resolve_inline_static_samplers_folds_all_scalar_alu_and_invalidates_scc() {
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| {
        0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    };
    let sopk = |op: u32, sdst: u32, imm: i16| {
        0xB000_0000 | (op << 23) | (sdst << 16) | (imm as u16 as u32)
    };
    let s_lit = |sdst: u32, lit: u32| [sop1(0x03, sdst, 0xFF), lit];
    let run = |words: &[u32]| {
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let prog = ir::build(&bytes, false, 16).expect("build synthetic IR");
        resolve_inline_static_samplers(&prog, 0).expect("resolve inline static samplers")
    };

    // Case 1: 32-bit shift, shift-add, negated logic, bitfield, pack, mul, addk, mulk.
    let mut isa1 = vec![
        sop2(0x1E, 16, 128 + 1, 128 + 28), // s_lshl_b32 s16, 1, 28 -> 0x1000_0000
        sop2(0x20, 16, 16, 128 + 4),       // s_lshr_b32 s16, s16, 4 -> 0x0100_0000
        sop2(0x22, 16, 16, 128 + 2),       // s_ashr_i32 s16, s16, 2 -> 0x0040_0000
        sop2(0x2E, 16, 16, 128 + 1),       // s_lshl1_add_u32 -> 0x0080_0001
        sop2(0x2F, 16, 16, 128 + 2),       // s_lshl2_add_u32 -> 0x0200_0006
        sop2(0x30, 16, 16, 128 + 3),       // s_lshl3_add_u32 -> 0x1000_0033
        sop2(0x31, 16, 16, 128 + 4),       // s_lshl4_add_u32 -> 0x0000_0334
        sopk(0x0F, 16, -4),                // s_addk_i32 s16, -4 -> 0x0000_0330
        sopk(0x10, 16, 2),                 // s_mulk_i32 s16, 2 -> 0x0000_0660
        // s17: s_not_b32 + s_andn2 + s_orn2 + s_nand + s_nor + s_xnor
        sop1(0x07, 17, 128 + 0),        // !0 = 0xFFFF_FFFF
        sop2(0x14, 17, 17, 128 + 0x0F), // & !0x0F = 0xFFFF_FFF0
        sop2(0x16, 17, 128 + 0x05, 17), // 0x05 | !0xFFFF_FFF0 = 0x0F
        sop2(0x18, 17, 17, 128 + 0x03), // !(0x0F & 0x03) = 0xFFFF_FFFC
        sop2(0x1A, 17, 17, 128 + 0x01), // !(0xFFFF_FFFC | 1) = 0x02
        sop2(0x1C, 17, 17, 128 + 0x02), // !(2 ^ 2) = 0xFFFF_FFFF
                                        // s18: s_bfe_u32, s_bfe_i32, s_pack_ll/lh/hh_b32_b16
    ];
    isa1.extend_from_slice(&s_lit(20, 0x1234_5678));
    isa1.extend_from_slice(&s_lit(21, (8 << 16) | 8)); // offset 8, width 8 -> 0x56
    isa1.extend_from_slice(&s_lit(22, (8 << 16) | 0)); // offset 0, width 8 -> 0x78
    isa1.push(sop2(0x27, 18, 20, 21)); // s_bfe_u32 -> 0x56
    isa1.push(sop2(0x28, 23, 18, 22)); // s_bfe_i32 -> 0x56
    isa1.extend_from_slice(&s_lit(24, 0xAABB_1122));
    isa1.push(sop2(0x32, 18, 24, 23)); // s_pack_ll_b32_b16 -> 0x0056_1122
    isa1.push(sop2(0x33, 25, 18, 24)); // s_pack_lh_b32_b16 -> 0xAABB_1122
    isa1.push(sop2(0x34, 18, 25, 24)); // s_pack_hh_b32_b16 -> 0xAABB_AABB
    // s19: s_mul_i32, s_mul_hi_u32, s_mul_hi_i32
    isa1.extend_from_slice(&s_lit(26, 0x8000_0000));
    isa1.push(sop2(0x35, 19, 26, 128 + 4)); // s_mul_hi_u32(0x8000_0000, 4) -> 2
    isa1.push(sop2(0x36, 27, 26, 128 + 2)); // s_mul_hi_i32(-2^31, 2) -> -1
    isa1.push(sop2(0x26, 19, 19, 27)); // s_mul_i32(2, -1) -> 0xFFFF_FFFE
    isa1.extend_from_slice(&[
        0xF080_0F08, // image_sample v[6:9], v[4:5], s[4:11], s[16:19] dim:2D
        0x0081_0604,
        0xBF81_0000, // s_endpgm
    ]);
    let (samplers1, sites1) = run(&isa1);
    assert_eq!(sites1.len(), 1);
    assert_eq!(samplers1.len(), 1);
    assert_eq!(
        samplers1[0].words,
        [0x0000_0660, 0xFFFF_FFFF, 0xAABB_AABB, 0xFFFF_FFFE]
    );

    // Case 2: 64-bit shift, not, bitwise, bitset0/1.
    let mut isa2 = Vec::new();
    isa2.extend_from_slice(&s_lit(16, 0x0000_000F));
    isa2.extend_from_slice(&s_lit(17, 0x0000_0000));
    isa2.push(sop2(0x1F, 16, 16, 128 + 30)); // s_lshl_b64 -> 0x0000_0003_C000_0000
    isa2.push(sop2(0x21, 16, 16, 128 + 2)); // s_lshr_b64 -> 0x0000_0000_F000_0000
    isa2.push(sop1(0x1E, 16, 128 + 63)); // s_bitset1_b64 bit 63 -> 0x8000_0000_F000_0000
    isa2.push(sop2(0x23, 16, 16, 128 + 4)); // s_ashr_i64 -> 0xF800_0000_0F00_0000
    isa2.push(sop1(0x1C, 16, 128 + 27)); // s_bitset0_b64 bit 27 -> 0xF800_0000_0700_0000
    isa2.push(sop1(0x08, 16, 16)); // s_not_b64 -> 0x07FF_FFFF_F8FF_FFFF
    isa2.extend_from_slice(&s_lit(18, 0x0000_000F));
    isa2.extend_from_slice(&s_lit(19, 0x0000_0000));
    isa2.push(sop2(0x0F, 18, 18, 128 + 0x05)); // s_and_b64 -> 0x0000_0000_0000_0005
    isa2.push(sop2(0x11, 18, 18, 128 + 0x02)); // s_or_b64 -> 0x0000_0000_0000_0007
    isa2.push(sop2(0x13, 18, 18, 128 + 0x01)); // s_xor_b64 -> 0x0000_0000_0000_0006
    isa2.push(sop2(0x15, 18, 18, 128 + 0x02)); // s_andn2_b64 -> 0x0000_0000_0000_0004
    isa2.extend_from_slice(&[
        0xF080_0F08, // image_sample v[6:9], v[4:5], s[4:11], s[16:19] dim:2D
        0x0081_0604,
        0xBF81_0000,
    ]);
    let (samplers2, _) = run(&isa2);
    assert_eq!(samplers2.len(), 1);
    assert_eq!(
        samplers2[0].words,
        [0xF8FF_FFFF, 0x07FF_FFFF, 0x0000_0004, 0x0000_0000]
    );

    // Case 3: SCC overwrite by s_lshl_b32 between s_add_u32 and s_addc_u32 must
    // invalidate known-zero carry so PcRelHi does NOT fold .rodata.
    // Rodata starts at word 12 (byte 48, 16-byte aligned); pc+4 is 4 -> delta = 44.
    let isa3 = vec![
        sop1(0x1F, 12, 0),        // [0]    s_getpc_b64 s[12:13] (pc+4 = 4)
        sop2(0x00, 12, 12, 0xFF), // [1..2] s_add_u32 s12, s12, 44 (sets scc_zero = true)
        44,
        sop2(0x1E, 14, 128 + 1, 128 + 4), // [3]    s_lshl_b32 s14, 1, 4 (clobbers SCC)
        sop2(0x04, 13, 13, 128),          // [4]    s_addc_u32 s13, s13, 0 (unknown carry)
        0xF400_0000 | (0x02 << 18) | (16 << 6) | (12 >> 1), // [5..6] s_load_dwordx4
        0x7D << 25,
        0xF080_0F08, // [7..8] image_sample
        0x0081_0604,
        0xBF81_0000, // [9]    s_endpgm
        0xBF80_0000, // [10]   nop pad
        0xBF80_0000, // [11]   nop pad to byte 48
        0x0000_0092, // [12..15] rodata S# (4-byte and 16-byte aligned)
        0x00C0_0000,
        0x0840_0000,
        0x8000_0000,
    ];
    let (samplers3, sites3) = run(&isa3);
    assert!(
        samplers3.is_empty() && sites3.is_empty(),
        "SCC clobber by s_lshl_b32 must prevent s_addc_u32 from folding PcRelHi"
    );
}

#[test]
fn resolve_inline_static_samplers_folds_brev_and_unary_sop1_bit_ops() {
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| {
        0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    };
    let s_lit = |sdst: u32, lit: u32| [sop1(0x03, sdst, 0xFF), lit];
    let run = |words: &[u32]| {
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let prog = ir::build(&bytes, false, 16).expect("build synthetic IR");
        resolve_inline_static_samplers(&prog, 0).expect("resolve inline static samplers")
    };

    // Case 1: s_brev_b32 for point-filtered SQ_IMG_SAMP_WORD2 patterns plus 0/1/MSB edges.
    for (imm, expected) in [
        (40u32, 0x1400_0000u32),
        (24, 0x1800_0000),
        (8, 0x1000_0000),
        (0, 0x0000_0000),
        (1, 0x8000_0000),
    ] {
        let mut isa = vec![
            sop1(0x03, 17, 128),
            sop1(0x0B, 18, 128 + imm), // s_brev_b32 s18, imm
        ];
        isa.extend_from_slice(&s_lit(16, 0x0000_0092));
        isa.extend_from_slice(&s_lit(20, 0x8000_0000));
        isa.push(sop1(0x0B, 19, 20)); // s_brev_b32 s19, 0x8000_0000 -> 1
        isa.extend_from_slice(&[
            0xF080_0F08, // image_sample v[6:9], v[4:5], s[4:11], s[16:19] dim:2D
            0x0081_0604,
            0xBF81_0000,
        ]);
        let (samplers, sites) = run(&isa);
        assert_eq!(sites.len(), 1);
        assert_eq!(samplers.len(), 1);
        assert_eq!(samplers[0].words, [0x0000_0092, 0, expected, 1]);
    }

    // Case 2: s_brev_b64 splits reversed 64-bit value back into (lo, hi).
    let mut isa_brev64 = Vec::new();
    isa_brev64.extend_from_slice(&s_lit(20, 0x9ABC_DEF0));
    isa_brev64.extend_from_slice(&s_lit(21, 0x1234_5678));
    isa_brev64.push(sop1(0x0C, 16, 20)); // s_brev_b64 s[16:17], s[20:21]
    isa_brev64.push(sop1(0x0C, 18, 128 + 40)); // s_brev_b64 s[18:19], 40 -> (0, 0x1400_0000)
    isa_brev64.extend_from_slice(&[0xF080_0F08, 0x0081_0604, 0xBF81_0000]);
    let rev64 = 0x1234_5678_9ABC_DEF0u64.reverse_bits();
    let (samplers_brev64, _) = run(&isa_brev64);
    assert_eq!(samplers_brev64.len(), 1);
    assert_eq!(
        samplers_brev64[0].words,
        [rev64 as u32, (rev64 >> 32) as u32, 0, 0x1400_0000]
    );

    // Case 3: s_abs_i32 (including i32::MIN), s_bcnt1_i32_b32, s_bcnt1_i32_b64.
    let mut isa_abs_bcnt = Vec::new();
    isa_abs_bcnt.extend_from_slice(&s_lit(20, i32::MIN as u32));
    isa_abs_bcnt.push(sop1(0x34, 16, 20)); // s_abs_i32(i32::MIN) -> 0x8000_0000
    isa_abs_bcnt.push(sop1(0x34, 17, 192 + 16)); // s_abs_i32(-16) -> 16
    isa_abs_bcnt.extend_from_slice(&s_lit(21, 0xA5A5_000F));
    isa_abs_bcnt.push(sop1(0x0F, 18, 21)); // s_bcnt1_i32_b32 -> 12
    isa_abs_bcnt.extend_from_slice(&s_lit(22, 0x0000_00F0));
    isa_abs_bcnt.extend_from_slice(&s_lit(23, 0x0F00_0000));
    isa_abs_bcnt.push(sop1(0x10, 19, 22)); // s_bcnt1_i32_b64 -> 8
    isa_abs_bcnt.extend_from_slice(&[0xF080_0F08, 0x0081_0604, 0xBF81_0000]);
    let (samplers_abs_bcnt, _) = run(&isa_abs_bcnt);
    assert_eq!(samplers_abs_bcnt.len(), 1);
    assert_eq!(samplers_abs_bcnt[0].words, [0x8000_0000, 16, 12, 8]);

    // Case 4: s_bcnt1_i32_b64 edge cases (0 -> 0, -1 -> 64) + s_abs_i32(0) -> 0 + s_bcnt1_i32_b32(u32::MAX) -> 32.
    let mut isa_bcnt_edges = Vec::new();
    isa_bcnt_edges.push(sop1(0x34, 16, 128)); // s_abs_i32(0) -> 0
    isa_bcnt_edges.push(sop1(0x0F, 17, 193)); // s_bcnt1_i32_b32(-1) -> 32
    isa_bcnt_edges.push(sop1(0x10, 18, 128)); // s_bcnt1_i32_b64(0) -> 0
    isa_bcnt_edges.push(sop1(0x10, 19, 193)); // s_bcnt1_i32_b64(-1) -> 64
    isa_bcnt_edges.extend_from_slice(&[0xF080_0F08, 0x0081_0604, 0xBF81_0000]);
    let (samplers_bcnt_edges, _) = run(&isa_bcnt_edges);
    assert_eq!(samplers_bcnt_edges.len(), 1);
    assert_eq!(samplers_bcnt_edges[0].words, [0, 32, 0, 64]);

    // Case 5: s_ff1_i32_b32/b64 and s_flbit_i32_b32/b64/i64 (zero & non-zero).
    let isa_scan0 = vec![
        sop1(0x13, 16, 128), // s_ff1_i32_b32(0) -> u32::MAX
        sop1(0x14, 17, 128), // s_ff1_i32_b64(0) -> u32::MAX
        sop1(0x15, 18, 128), // s_flbit_i32_b32(0) -> u32::MAX
        sop1(0x16, 19, 128), // s_flbit_i32_b64(0) -> u32::MAX
        0xF080_0F08,
        0x0081_0604,
        0xBF81_0000,
    ];
    let (samplers_scan0, _) = run(&isa_scan0);
    assert_eq!(samplers_scan0.len(), 1);
    assert_eq!(
        samplers_scan0[0].words,
        [u32::MAX, u32::MAX, u32::MAX, u32::MAX]
    );

    let mut isa_scan_nz = Vec::new();
    isa_scan_nz.extend_from_slice(&s_lit(20, 0x0010_0000));
    isa_scan_nz.push(sop1(0x13, 16, 20)); // s_ff1_i32_b32 -> 20
    isa_scan_nz.extend_from_slice(&s_lit(22, 0));
    isa_scan_nz.extend_from_slice(&s_lit(23, 0x0800_0000));
    isa_scan_nz.push(sop1(0x14, 17, 22)); // s_ff1_i32_b64 -> 59
    isa_scan_nz.push(sop1(0x15, 18, 128 + 16)); // s_flbit_i32_b32(16) -> 27
    isa_scan_nz.extend_from_slice(&s_lit(24, 0x8000_0000));
    isa_scan_nz.extend_from_slice(&s_lit(25, 0));
    isa_scan_nz.push(sop1(0x16, 19, 24)); // s_flbit_i32_b64(1 << 31) -> 32
    isa_scan_nz.extend_from_slice(&[0xF080_0F08, 0x0081_0604, 0xBF81_0000]);
    let (samplers_scan_nz, _) = run(&isa_scan_nz);
    assert_eq!(samplers_scan_nz.len(), 1);
    assert_eq!(samplers_scan_nz[0].words, [20, 59, 27, 32]);

    let mut isa_flbit_i64 = Vec::new();
    isa_flbit_i64.push(sop1(0x18, 16, 128)); // s_flbit_i32_i64(0) -> u32::MAX
    isa_flbit_i64.push(sop1(0x18, 17, 193)); // s_flbit_i32_i64(-1) -> u32::MAX
    isa_flbit_i64.push(sop1(0x18, 18, 194)); // s_flbit_i32_i64(-2) -> 63
    isa_flbit_i64.extend_from_slice(&s_lit(20, 0));
    isa_flbit_i64.extend_from_slice(&s_lit(21, 0x8000_0000));
    isa_flbit_i64.push(sop1(0x18, 19, 20)); // s_flbit_i32_i64(i64::MIN) -> 1
    isa_flbit_i64.extend_from_slice(&[0xF080_0F08, 0x0081_0604, 0xBF81_0000]);
    let (samplers_flbit_i64, _) = run(&isa_flbit_i64);
    assert_eq!(samplers_flbit_i64.len(), 1);
    assert_eq!(samplers_flbit_i64[0].words, [u32::MAX, u32::MAX, 63, 1]);

    // Case 6: SCC-clobber negative cases for every new SCC-writing op
    // (s_abs_i32, s_bcnt1_i32_b32, s_bcnt1_i32_b64), and preservation for s_brev_b32.
    let scc_case = |mid_inst: u32| {
        vec![
            sop1(0x1F, 12, 0),        // [0]    s_getpc_b64 s[12:13] (pc+4 = 4)
            sop2(0x00, 12, 12, 0xFF), // [1..2] s_add_u32 s12, s12, 44 (sets scc_zero = true)
            44,
            mid_inst,                // [3]    candidate op between s_add_u32 and s_addc_u32
            sop2(0x04, 13, 13, 128), // [4]    s_addc_u32 s13, s13, 0
            0xF400_0000 | (0x02 << 18) | (16 << 6) | (12 >> 1), // [5..6] s_load_dwordx4
            0x7D << 25,
            0xF080_0F08, // [7..8] image_sample
            0x0081_0604,
            0xBF81_0000, // [9]    s_endpgm
            0xBF80_0000, // [10]   nop pad
            0xBF80_0000, // [11]   nop pad to byte 48
            0x0000_0092, // [12..15] rodata S# (16-byte aligned)
            0x00C0_0000,
            0x1400_0000,
            0x8000_0000,
        ]
    };
    for (label, clobber) in [
        ("s_abs_i32", sop1(0x34, 14, 193)),
        ("s_bcnt1_i32_b32", sop1(0x0F, 14, 128 + 3)),
        ("s_bcnt1_i32_b64", sop1(0x10, 14, 128 + 3)),
    ] {
        let (samplers, sites) = run(&scc_case(clobber));
        assert!(
            samplers.is_empty() && sites.is_empty(),
            "SCC clobber by {label} must prevent s_addc_u32 from folding PcRelHi"
        );
    }
    // s_brev_b32 has no SCC write in GFX10 / gfx10-spv, so scc_zero must remain intact.
    let (samplers_preserved, sites_preserved) = run(&scc_case(sop1(0x0B, 14, 128 + 40)));
    assert_eq!(sites_preserved.len(), 1);
    assert_eq!(samplers_preserved.len(), 1);
    assert_eq!(
        samplers_preserved[0].words,
        [0x0000_0092, 0x00C0_0000, 0x1400_0000, 0x8000_0000]
    );

    // Case 7: Entry SGPR through s_brev_b32 stays Bottom -> unlowered.
    let entry_brev = vec![
        sop1(0x03, 16, 128),
        sop1(0x03, 17, 128),
        sop1(0x0B, 18, 4), // s_brev_b32 s18, s4 (entry!)
        sop1(0x03, 19, 128),
        0xF080_0F08,
        0x0081_0604,
        0xBF81_0000,
    ];
    let (samplers_entry, sites_entry) = run(&entry_brev);
    assert!(samplers_entry.is_empty() && sites_entry.is_empty());
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn build_synthetic_sig_chunk(elements: &[(&str, u32, u32, u32, u8, u8)]) -> Vec<u8> {
    // elements: (semantic_name, sysval, component_type, register, mask, rw_mask)
    let mut chunk = Vec::new();
    chunk.extend_from_slice(&(elements.len() as u32).to_le_bytes());
    chunk.extend_from_slice(&8u32.to_le_bytes());
    let mut str_table = Vec::new();
    let table_start = 8 + elements.len() * 32;
    for &(name, sysval, comp_type, register, mask, rw_mask) in elements {
        let name_off = (table_start + str_table.len()) as u32;
        str_table.extend_from_slice(name.as_bytes());
        str_table.push(0);
        chunk.extend_from_slice(&0u32.to_le_bytes()); // stream
        chunk.extend_from_slice(&name_off.to_le_bytes());
        chunk.extend_from_slice(&0u32.to_le_bytes()); // semantic_index
        chunk.extend_from_slice(&sysval.to_le_bytes());
        chunk.extend_from_slice(&comp_type.to_le_bytes());
        chunk.extend_from_slice(&register.to_le_bytes());
        chunk.push(mask);
        chunk.push(rw_mask);
        chunk.extend_from_slice(&[0u8; 6]);
    }
    chunk.extend_from_slice(&str_table);
    while chunk.len() % 4 != 0 {
        chunk.push(0);
    }
    chunk
}

fn build_synthetic_nobc_dxbc(
    stage: ShaderStage,
    isa_words: &[u32],
    isg1_elems: &[(&str, u32, u32, u32, u8, u8)],
    osg1_elems: &[(&str, u32, u32, u32, u8, u8)],
) -> (Vec<u8>, Vec<u8>) {
    build_synthetic_nobc_dxbc_with_ps_ena(stage, isa_words, isg1_elems, osg1_elems, None)
}

/// With `ps_input_ena`, the header is long enough to hold `SPI_PS_INPUT_ENA` at `+0x248`.
fn build_synthetic_nobc_dxbc_with_ps_ena(
    stage: ShaderStage,
    isa_words: &[u32],
    isg1_elems: &[(&str, u32, u32, u32, u8, u8)],
    osg1_elems: &[(&str, u32, u32, u32, u8, u8)],
    ps_input_ena: Option<u32>,
) -> (Vec<u8>, Vec<u8>) {
    // Only a pixel shader is compiled from its own table.
    let (table_at, table) = if stage == ShaderStage::Fragment {
        super::param_map_tests::identity_linkage_table(isa_words)
    } else {
        (0, Vec::new())
    };
    build_synthetic_nobc_dxbc_with_table(
        stage,
        isa_words,
        isg1_elems,
        osg1_elems,
        (table_at, &table),
        ps_input_ena,
    )
}

/// [`build_synthetic_nobc_dxbc`] with the given bytes at the given offset of the shader header.
pub(super) fn build_synthetic_nobc_dxbc_with_table(
    stage: ShaderStage,
    isa_words: &[u32],
    isg1_elems: &[(&str, u32, u32, u32, u8, u8)],
    osg1_elems: &[(&str, u32, u32, u32, u8, u8)],
    (table_at, table): (usize, &[u8]),
    ps_input_ena: Option<u32>,
) -> (Vec<u8>, Vec<u8>) {
    use std::io::Write as _;

    use flate2::Compression;
    use flate2::write::ZlibEncoder;

    let isa = words_to_bytes(isa_words);
    // A header with a table or an input word is as long as a real one needs to be.
    let code_off = match ps_input_ena {
        Some(_) => 0x250,
        None if table.is_empty() => FSSM_MIN_HEADER_BYTES,
        None => 0x2c0,
    };
    let code_size = isa.len();
    let code_end = code_off + code_size;
    let mut fssm = vec![0u8; code_end];
    if !table.is_empty() {
        fssm[table_at..table_at + table.len()].copy_from_slice(table);
    }
    if let Some(ena) = ps_input_ena {
        fssm[0xF0..0xF4].copy_from_slice(&FSSM_NO_USER_DATA_OFFSET.to_le_bytes());
        fssm[0x248..0x24C].copy_from_slice(&ena.to_le_bytes());
    }
    fssm[0x00..0x04].copy_from_slice(&FSSM_MAGIC);
    fssm[0x04..0x08].copy_from_slice(&FSSM_VERSION.to_le_bytes());
    fssm[0x08..0x0C].copy_from_slice(&((code_end - 16) as u32).to_le_bytes());
    fssm[0x10..0x14].copy_from_slice(&3u32.to_le_bytes());
    fssm[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
    fssm[0xC8..0xCC].copy_from_slice(&(code_size as u32).to_le_bytes());
    fssm[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
    fssm[code_off..code_end].copy_from_slice(&isa);

    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&fssm).expect("zlib write");
    let compressed = enc.finish().expect("zlib finish");

    let mut xbch = vec![0u8; XBCH_HEADER_BYTES + compressed.len()];
    xbch[0x00..0x04].copy_from_slice(&XBCH_MAGIC);
    xbch[0x04..0x08].copy_from_slice(&XBCH_VERSION.to_le_bytes());
    xbch[0x08..0x0C].copy_from_slice(&(compressed.len() as u32).to_le_bytes());
    xbch[0x10..0x14].copy_from_slice(&(fssm.len() as u32).to_le_bytes());
    xbch[XBCH_HEADER_BYTES..].copy_from_slice(&compressed);

    let stage_kind = match stage {
        ShaderStage::Fragment => 0u32,
        ShaderStage::Vertex => 1u32,
        ShaderStage::Compute => 5u32,
        _ => panic!("unsupported synthetic stage"),
    };
    let program_version = (stage_kind << 16) | (6u32 << 4);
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

    let mut owned_chunks: Vec<(&[u8; 4], Vec<u8>)> = Vec::new();
    if !isg1_elems.is_empty() {
        owned_chunks.push((b"ISG1", build_synthetic_sig_chunk(isg1_elems)));
    }
    if !osg1_elems.is_empty() {
        owned_chunks.push((b"OSG1", build_synthetic_sig_chunk(osg1_elems)));
    }
    owned_chunks.push((b"DXIL", dxil.clone()));

    let header_len = 32 + 4 * owned_chunks.len();
    let mut body = Vec::new();
    let mut offsets = Vec::new();
    for (fourcc, payload) in &owned_chunks {
        offsets.push((header_len + body.len()) as u32);
        body.extend_from_slice(*fourcc);
        body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        body.extend_from_slice(payload);
    }
    let mut dxbc = Vec::with_capacity(header_len + body.len());
    dxbc.extend_from_slice(b"DXBC");
    dxbc.extend_from_slice(&[0u8; 16]);
    dxbc.extend_from_slice(&1u32.to_le_bytes());
    dxbc.extend_from_slice(&((header_len + body.len()) as u32).to_le_bytes());
    dxbc.extend_from_slice(&(owned_chunks.len() as u32).to_le_bytes());
    for off in offsets {
        dxbc.extend_from_slice(&off.to_le_bytes());
    }
    dxbc.extend_from_slice(&body);
    (dxbc, dxil)
}

fn validate_spirv_if_available(words: &[u32]) {
    use std::io::Write as _;
    use std::process::{Command, Stdio};

    if let Ok(mut child) = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        let bytes = words_to_bytes(words);
        child
            .stdin
            .take()
            .expect("stdin")
            .write_all(&bytes)
            .expect("write spirv bytes");
        let out = child.wait_with_output().expect("wait spirv-val");
        assert!(
            out.status.success(),
            "spirv-val failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn vertex_scratch_vgpr_compiles_above_hw_prefix_and_rejects_low_unmapped() {
    use crate::dxbc::parse_dxbc_container;
    use crate::shader::SPIRV_MAGIC;

    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    let exp_pos0_done = |v0: u32, v1: u32, v2: u32, v3: u32| {
        [
            0xF800_0000 | (1 << 11) | (12 << 4) | 0xF,
            (v3 << 24) | (v2 << 16) | (v1 << 8) | v0,
        ]
    };

    // 1. Vertex reading SV_VertexID (v0) and using high scratch VGPR v8
    //    across a conditional phi (8 >= hardware_vgprs=4).
    let mut isa_ok = vec![
        0xBF88_0001,               // [0] s_cbranch_execz +1 -> [2]
        vop1(1, 8, 0xF2),          // [1] v_mov_b32 v8, 1.0
        vop2(0x03, 9, 256 + 8, 0), // [2] v_add_f32 v9, v8, v0
    ];
    isa_ok.extend_from_slice(&exp_pos0_done(9, 8, 8, 8));
    isa_ok.push(S_ENDPGM);
    isa_ok.push(S_CODE_END);

    let (dxbc_ok, dxil_ok) = build_synthetic_nobc_dxbc(
        ShaderStage::Vertex,
        &isa_ok,
        &[("SV_VertexID", 0, 1, 0, 0x1, 0x1)],
        &[("SV_Position", 1, 3, 0, 0xF, 0xF)],
    );
    let container_ok = parse_dxbc_container(&dxbc_ok).expect("parse VS ok");
    let spv = compile_nobc_fssm_to_spirv(&container_ok, &dxil_ok, ShaderStage::Vertex, None)
        .expect("VS with high scratch VGPR should compile");
    assert_eq!(spv[0], SPIRV_MAGIC);
    validate_spirv_if_available(&spv);

    // 2. Same pattern on v2 (below hardware_vgprs=4) must fail closed.
    let mut isa_low = vec![
        0xBF88_0001,               // [0] s_cbranch_execz +1 -> [2]
        vop1(1, 2, 0xF2),          // [1] v_mov_b32 v2, 1.0
        vop2(0x03, 9, 256 + 2, 0), // [2] v_add_f32 v9, v2, v0
    ];
    isa_low.extend_from_slice(&exp_pos0_done(9, 2, 2, 2));
    isa_low.push(S_ENDPGM);
    isa_low.push(S_CODE_END);

    let (dxbc_low, dxil_low) = build_synthetic_nobc_dxbc(
        ShaderStage::Vertex,
        &isa_low,
        &[("SV_VertexID", 0, 1, 0, 0x1, 0x1)],
        &[("SV_Position", 1, 3, 0, 0xF, 0xF)],
    );
    let container_low = parse_dxbc_container(&dxbc_low).expect("parse VS low");
    let err = compile_nobc_fssm_to_spirv(&container_low, &dxil_low, ShaderStage::Vertex, None)
        .expect_err("VS unmapped low VGPR v2 must fail closed");
    assert!(
        matches!(
            err,
            ShaderBridgeError::Unsupported("NOBC FSSM vertex VGPR input mapping unavailable")
        ),
        "unexpected error: {err:?}"
    );

    // 3. Declared ISG1 attribute at row 1 (v8..v11) raises hardware_vgprs to 12,
    //    so scratch v9 fails closed while scratch v12 compiles.
    let mut isa_v12 = vec![
        0xBF88_0001,                 // [0] s_cbranch_execz +1 -> [2]
        vop1(1, 12, 0xF2),           // [1] v_mov_b32 v12, 1.0
        vop2(0x03, 13, 256 + 12, 0), // [2] v_add_f32 v13, v12, v0
    ];
    isa_v12.extend_from_slice(&exp_pos0_done(13, 12, 12, 12));
    isa_v12.push(S_ENDPGM);
    isa_v12.push(S_CODE_END);

    let (dxbc_v12, dxil_v12) = build_synthetic_nobc_dxbc(
        ShaderStage::Vertex,
        &isa_v12,
        &[("TEXCOORD", 0, 3, 1, 0xF, 0xF)],
        &[("SV_Position", 1, 3, 0, 0xF, 0xF)],
    );
    let container_v12 = parse_dxbc_container(&dxbc_v12).expect("parse VS attr1");
    let spv_v12 = compile_nobc_fssm_to_spirv(&container_v12, &dxil_v12, ShaderStage::Vertex, None)
        .expect("VS scratch v12 >= hw_vgprs=12 should compile");
    assert_eq!(spv_v12[0], SPIRV_MAGIC);
    validate_spirv_if_available(&spv_v12);

    // Sparse attribute row 1 (v8..v11) with scratch v5 (< 12) must fail closed.
    let mut isa_sparse = vec![0xBF88_0001, vop1(1, 5, 0xF2), vop2(0x03, 13, 256 + 5, 0)];
    isa_sparse.extend_from_slice(&exp_pos0_done(13, 5, 5, 5));
    isa_sparse.push(S_ENDPGM);
    isa_sparse.push(S_CODE_END);
    let (dxbc_sparse, dxil_sparse) = build_synthetic_nobc_dxbc(
        ShaderStage::Vertex,
        &isa_sparse,
        &[("TEXCOORD", 0, 3, 1, 0xF, 0xF)],
        &[("SV_Position", 1, 3, 0, 0xF, 0xF)],
    );
    let container_sparse = parse_dxbc_container(&dxbc_sparse).expect("parse VS sparse");
    assert!(
        compile_nobc_fssm_to_spirv(&container_sparse, &dxil_sparse, ShaderStage::Vertex, None)
            .is_err(),
        "VS sparse unmapped v5 < hw_vgprs=12 must fail closed"
    );
}

#[test]
fn fragment_multi_hop_phi_scratch_vgpr_compiles_and_rejects_low_or_cycle() {
    use crate::dxbc::parse_dxbc_container;
    use crate::shader::SPIRV_MAGIC;

    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let exp_mrt0_done = |v0: u32, v1: u32, v2: u32, v3: u32| {
        [
            0xF800_0000 | (1 << 11) | (0 << 4) | 0xF,
            (v3 << 24) | (v2 << 16) | (v1 << 8) | v0,
        ]
    };

    // 1. Nested branch / multi-hop phi on high scratch v8 (with SV_Position.x at v2 => hw_vgprs=3).
    //    [0] s_cbranch_execz +3 -> [4] (outer merge: phi(v8_entry, inner_phi))
    //    [1] s_cbranch_execz +1 -> [3] (inner merge: phi(v8_entry, v8_1))
    //    [2] v_mov_b32 v8, 1.0
    //    [3] s_nop 0
    //    [4] exp mrt0, v8, v2, v2, v2
    //    [6] s_endpgm
    let mut isa_ok = vec![
        0xBF88_0003,      // [0] s_cbranch_execz +3 -> [4]
        0xBF88_0001,      // [1] s_cbranch_execz +1 -> [3]
        vop1(1, 8, 0xF2), // [2] v_mov_b32 v8, 1.0
        S_NOP_0,          // [3] inner merge
    ];
    isa_ok.extend_from_slice(&exp_mrt0_done(8, 2, 2, 2)); // [4..5] outer merge
    isa_ok.push(S_ENDPGM);
    isa_ok.push(S_CODE_END);

    let (dxbc_ok, dxil_ok) = build_synthetic_nobc_dxbc(
        ShaderStage::Fragment,
        &isa_ok,
        &[("SV_Position", 1, 3, 0, 0x1, 0x1)],
        &[("SV_Target", 0, 3, 0, 0xF, 0xF)],
    );
    let container_ok = parse_dxbc_container(&dxbc_ok).expect("parse FS multi-hop ok");
    let spv = compile_nobc_fssm_to_spirv(&container_ok, &dxil_ok, ShaderStage::Fragment, None)
        .expect("FS multi-hop scratch v8 should compile");
    assert_eq!(spv[0], SPIRV_MAGIC);
    validate_spirv_if_available(&spv);

    // 2. Unmapped low VGPR v1 below hardware_vgprs=3 (SV_Position.x at v2) must fail closed.
    let mut isa_low = vec![0xBF88_0001, vop1(1, 1, 0xF2)];
    isa_low.extend_from_slice(&exp_mrt0_done(1, 2, 2, 2));
    isa_low.push(S_ENDPGM);
    isa_low.push(S_CODE_END);
    let (dxbc_low, dxil_low) = build_synthetic_nobc_dxbc(
        ShaderStage::Fragment,
        &isa_low,
        &[("SV_Position", 1, 3, 0, 0x1, 0x1)],
        &[("SV_Target", 0, 3, 0, 0xF, 0xF)],
    );
    let container_low = parse_dxbc_container(&dxbc_low).expect("parse FS low");
    let err = compile_nobc_fssm_to_spirv(&container_low, &dxil_low, ShaderStage::Fragment, None)
        .expect_err("FS unmapped low VGPR v1 must fail closed");
    assert!(
        matches!(
            err,
            ShaderBridgeError::Unsupported("NOBC FSSM fragment VGPR input mapping unavailable")
        ),
        "unexpected error: {err:?}"
    );

    // 3. Direct read of v8 (no local write / no phi) must fail closed.
    let mut isa_direct = Vec::new();
    isa_direct.extend_from_slice(&exp_mrt0_done(8, 2, 2, 2));
    isa_direct.push(S_ENDPGM);
    isa_direct.push(S_CODE_END);
    let (dxbc_direct, dxil_direct) = build_synthetic_nobc_dxbc(
        ShaderStage::Fragment,
        &isa_direct,
        &[("SV_Position", 1, 3, 0, 0x1, 0x1)],
        &[("SV_Target", 0, 3, 0, 0xF, 0xF)],
    );
    let container_direct = parse_dxbc_container(&dxbc_direct).expect("parse FS direct");
    assert!(
        compile_nobc_fssm_to_spirv(&container_direct, &dxil_direct, ShaderStage::Fragment, None)
            .is_err(),
        "FS direct read of unmapped v8 must fail closed"
    );

    // 4. Pure phi cycle on v8 with no local write must fail closed.
    let mut isa_cycle = vec![
        S_NOP_0,     // [0] entry block
        S_NOP_0,     // [1] loop header
        0xBF89_FFFE, // [2] s_cbranch_execnz -2 -> [1]
    ];
    isa_cycle.extend_from_slice(&exp_mrt0_done(8, 2, 2, 2));
    isa_cycle.push(S_ENDPGM);
    isa_cycle.push(S_CODE_END);
    let (dxbc_cycle, dxil_cycle) = build_synthetic_nobc_dxbc(
        ShaderStage::Fragment,
        &isa_cycle,
        &[("SV_Position", 1, 3, 0, 0x1, 0x1)],
        &[("SV_Target", 0, 3, 0, 0xF, 0xF)],
    );
    let container_cycle = parse_dxbc_container(&dxbc_cycle).expect("parse FS cycle");
    assert!(
        compile_nobc_fssm_to_spirv(&container_cycle, &dxil_cycle, ShaderStage::Fragment, None)
            .is_err(),
        "FS pure phi cycle without local write must fail closed"
    );
}

#[test]
fn vertex_sparse_slots_omit_hardware_vgprs_for_old_value_and_partial_writes() {
    use crate::dxbc::parse_dxbc_container;
    use crate::shader::SPIRV_MAGIC;

    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let exp_pos0_done = |v0: u32, v1: u32, v2: u32, v3: u32| {
        [
            0xF800_0000 | (1 << 11) | (12 << 4) | 0xF,
            (v3 << 24) | (v2 << 16) | (v1 << 8) | v0,
        ]
    };

    // VS reads v0 (SV_VertexID), omits v3 (SV_InstanceId), declares a 3-component
    // ISG1 attribute at row 0 (v4..v6, leaving channel gap v7) plus row 1 x (v8),
    // so v1/v2/v3/v7 are all sparse unread slots strictly below hw_vgprs = 9.
    let inputs = [
        ("SV_VertexID", 0, 1, 0, 0x1, 0x1),
        ("TEXCOORD", 0, 3, 0, 0x7, 0x7),
        ("TEXCOORD", 0, 3, 1, 0x1, 0x1),
    ];
    let outputs = [("SV_Position", 1, 3, 0, 0xF, 0xF)];

    // 1. Partial 16-bit writes (v_cvt_f16_f32 preserves high 16 bits) to v1/v2/v3/v7,
    //    exported as full 32-bit values so the old high half flows into the export.
    let mut isa_partial = vec![
        vop1(0x0A, 1, 256 + 0), // v_cvt_f16_f32 v1, v0
        vop1(0x0A, 2, 256 + 4), // v_cvt_f16_f32 v2, v4
        vop1(0x0A, 3, 256 + 5), // v_cvt_f16_f32 v3, v5
        vop1(0x0A, 7, 256 + 8), // v_cvt_f16_f32 v7, v8
    ];
    isa_partial.extend_from_slice(&exp_pos0_done(1, 2, 3, 7));
    isa_partial.push(S_ENDPGM);
    isa_partial.push(S_CODE_END);

    let (dxbc_partial, dxil_partial) =
        build_synthetic_nobc_dxbc(ShaderStage::Vertex, &isa_partial, &inputs, &outputs);
    let container_partial = parse_dxbc_container(&dxbc_partial).expect("parse VS partial");
    let spv_partial =
        compile_nobc_fssm_to_spirv(&container_partial, &dxil_partial, ShaderStage::Vertex, None)
            .expect("VS partial 16-bit writes into sparse v1/v2/v3/v7 must compile");
    assert_eq!(spv_partial[0], SPIRV_MAGIC);
    validate_spirv_if_available(&spv_partial);

    // 2. Writes to v1/v2/v3/v7 under non-all-active EXEC (saveexec/restore).
    let mut isa_exec = vec![
        0x7D88_0084,         // v_cmp_gt_u32 vcc, 4, v0
        sop1(0x3C, 0, 0x6A), // s_and_saveexec_b32 s0, vcc_lo
        vop1(0x01, 1, 0xF2), // v_mov_b32 v1, 1.0
        vop1(0x01, 2, 0xF2), // v_mov_b32 v2, 1.0
        vop1(0x01, 3, 0xF2), // v_mov_b32 v3, 1.0
        vop1(0x01, 7, 0xF2), // v_mov_b32 v7, 1.0
        sop1(0x03, 0x7E, 0), // s_mov_b32 exec_lo, s0
    ];
    isa_exec.extend_from_slice(&exp_pos0_done(1, 2, 3, 7));
    isa_exec.push(S_ENDPGM);
    isa_exec.push(S_CODE_END);

    let (dxbc_exec, dxil_exec) =
        build_synthetic_nobc_dxbc(ShaderStage::Vertex, &isa_exec, &inputs, &outputs);
    let container_exec = parse_dxbc_container(&dxbc_exec).expect("parse VS masked exec");
    let spv_exec =
        compile_nobc_fssm_to_spirv(&container_exec, &dxil_exec, ShaderStage::Vertex, None)
            .expect("VS masked-EXEC writes into sparse v1/v2/v3/v7 must compile");
    assert_eq!(spv_exec[0], SPIRV_MAGIC);
    validate_spirv_if_available(&spv_exec);
}

#[test]
fn fragment_sparse_barycentric_slots_omit_hardware_vgprs() {
    use crate::dxbc::parse_dxbc_container;
    use crate::shader::SPIRV_MAGIC;

    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let exp_mrt0_done = |v0: u32, v1: u32, v2: u32, v3: u32| {
        [
            0xF800_0000 | (1 << 11) | (0 << 4) | 0xF,
            (v3 << 24) | (v2 << 16) | (v1 << 8) | v0,
        ]
    };

    // PS declares SV_Position.xyzw at v2..v5 (hw_vgprs = 6) and does NOT use
    // v0/v1 barycentrics.
    let inputs = [("SV_Position", 1, 3, 0, 0xF, 0xF)];
    let outputs = [("SV_Target", 0, 3, 0, 0xF, 0xF)];

    // 1. Partial 16-bit writes into unread v0/v1, exported alongside v4/v5.
    let mut isa_partial = vec![
        vop1(0x0A, 0, 256 + 2), // v_cvt_f16_f32 v0, v2
        vop1(0x0A, 1, 256 + 3), // v_cvt_f16_f32 v1, v3
    ];
    isa_partial.extend_from_slice(&exp_mrt0_done(0, 1, 4, 5));
    isa_partial.push(S_ENDPGM);
    isa_partial.push(S_CODE_END);

    let (dxbc_partial, dxil_partial) =
        build_synthetic_nobc_dxbc(ShaderStage::Fragment, &isa_partial, &inputs, &outputs);
    let container_partial = parse_dxbc_container(&dxbc_partial).expect("parse PS partial");
    let spv_partial = compile_nobc_fssm_to_spirv(
        &container_partial,
        &dxil_partial,
        ShaderStage::Fragment,
        None,
    )
    .expect("PS partial 16-bit writes into sparse v0/v1 must compile");
    assert_eq!(spv_partial[0], SPIRV_MAGIC);
    validate_spirv_if_available(&spv_partial);

    // 2. Writes to unread v0/v1 under non-all-active EXEC (saveexec/restore).
    let mut isa_exec = vec![
        0x7D88_0084 | (2 << 9), // v_cmp_gt_u32 vcc, 4, v2
        sop1(0x3C, 0, 0x6A),    // s_and_saveexec_b32 s0, vcc_lo
        vop1(0x01, 0, 0xF2),    // v_mov_b32 v0, 1.0
        vop1(0x01, 1, 0xF2),    // v_mov_b32 v1, 1.0
        sop1(0x03, 0x7E, 0),    // s_mov_b32 exec_lo, s0
    ];
    isa_exec.extend_from_slice(&exp_mrt0_done(0, 1, 4, 5));
    isa_exec.push(S_ENDPGM);
    isa_exec.push(S_CODE_END);

    let (dxbc_exec, dxil_exec) =
        build_synthetic_nobc_dxbc(ShaderStage::Fragment, &isa_exec, &inputs, &outputs);
    let container_exec = parse_dxbc_container(&dxbc_exec).expect("parse PS masked exec");
    let spv_exec =
        compile_nobc_fssm_to_spirv(&container_exec, &dxil_exec, ShaderStage::Fragment, None)
            .expect("PS masked-EXEC writes into sparse v0/v1 must compile");
    assert_eq!(spv_exec[0], SPIRV_MAGIC);
    validate_spirv_if_available(&spv_exec);
}

#[test]
fn fragment_sv_is_front_face_maps_builtin_and_rejects_duplicate() {
    use crate::dxbc::parse_dxbc_container;
    use crate::shader::SPIRV_MAGIC;

    let exp_mrt0_done = |v0: u32, v1: u32, v2: u32, v3: u32| {
        [
            0xF800_0000 | (1 << 11) | (0 << 4) | 0xF,
            (v3 << 24) | (v2 << 16) | (v1 << 8) | v0,
        ]
    };

    // SV_Position.xyzw at v2..v5, SV_IsFrontFace at v6 (rw_mask=0x1).
    let mut isa_words = Vec::new();
    isa_words.extend_from_slice(&exp_mrt0_done(2, 3, 4, 6));
    isa_words.push(S_ENDPGM);
    isa_words.push(S_CODE_END);

    let (dxbc, dxil) = build_synthetic_nobc_dxbc(
        ShaderStage::Fragment,
        &isa_words,
        &[
            ("SV_Position", 1, 3, 0, 0xF, 0xF),
            ("SV_IsFrontFace", 9, 1, 1, 0x1, 0x1),
        ],
        &[("SV_Target", 0, 3, 0, 0xF, 0xF)],
    );
    let container = parse_dxbc_container(&dxbc).expect("parse FS FrontFace");
    let spv = compile_nobc_fssm_to_spirv(&container, &dxil, ShaderStage::Fragment, None)
        .expect("FS SV_Position + SV_IsFrontFace should compile");
    assert_eq!(spv[0], SPIRV_MAGIC);
    validate_spirv_if_available(&spv);

    // Confirm SPIR-V decorates a variable with BuiltIn FrontFacing (17) and FragCoord (15).
    const OP_DECORATE: u32 = 71;
    const DECORATION_BUILTIN: u32 = 11;
    const BUILTIN_FRAG_COORD: u32 = 15;
    const BUILTIN_FRONT_FACING: u32 = 17;
    let mut saw_frag_coord = false;
    let mut saw_front_facing = false;
    let mut idx = 5;
    while idx < spv.len() {
        let wc = (spv[idx] >> 16) as usize;
        let op = spv[idx] & 0xFFFF;
        let ops = &spv[idx + 1..idx + wc];
        if op == OP_DECORATE && ops.len() >= 3 && ops[1] == DECORATION_BUILTIN {
            if ops[2] == BUILTIN_FRAG_COORD {
                saw_frag_coord = true;
            }
            if ops[2] == BUILTIN_FRONT_FACING {
                saw_front_facing = true;
            }
        }
        idx += wc;
    }
    assert!(saw_frag_coord, "expected BuiltIn FragCoord");
    assert!(saw_front_facing, "expected BuiltIn FrontFacing");

    // Duplicate SV_IsFrontFace must fail closed cleanly.
    let (dxbc_dup, dxil_dup) = build_synthetic_nobc_dxbc(
        ShaderStage::Fragment,
        &isa_words,
        &[
            ("SV_Position", 1, 3, 0, 0xF, 0xF),
            ("SV_IsFrontFace", 9, 1, 1, 0x1, 0x1),
            ("sv_isfrontface", 9, 1, 2, 0x1, 0x1),
        ],
        &[("SV_Target", 0, 3, 0, 0xF, 0xF)],
    );
    let container_dup = parse_dxbc_container(&dxbc_dup).expect("parse FS dup FrontFace");
    let err = compile_nobc_fssm_to_spirv(&container_dup, &dxil_dup, ShaderStage::Fragment, None)
        .expect_err("duplicate SV_IsFrontFace must fail closed");
    assert!(
        matches!(
            err,
            ShaderBridgeError::Unsupported("NOBC FSSM fragment duplicate SV_IsFrontFace input")
        ),
        "unexpected error: {err:?}"
    );
}

#[test]
fn fragment_valu_f16_barycentric_detection_handles_vgpr_and_literal_src1() {
    use crate::dxbc::parse_dxbc_container;

    let unpacked_stub = UnpackedFssm {
        stage: Some(ShaderStage::Fragment),
        xbch_version: XBCH_VERSION,
        fssm_version: FSSM_VERSION,
        body_len: 0,
        section_count: 0,
        code_off: 0,
        code_size: 0,
        code_end: 0,
        user_data: Vec::new(),
        table1: Vec::new(),
        raw: Vec::new(),
        isa: Vec::new(),
    };
    let (dxbc_empty, _) = build_synthetic_nobc_dxbc(
        ShaderStage::Fragment,
        &[S_ENDPGM],
        &[],
        &[("SV_Target", 0, 3, 0, 0xF, 0xF)],
    );
    let container = parse_dxbc_container(&dxbc_empty).expect("parse empty FS container");
    let covered = [false; FIRST_SPECIAL_SGPR as usize];

    // 1. VGPR src[1] on v_interp_p1ll_f16 (v0) and v_interp_p2_f16 (v1) maps PerspectiveCenter(0, 1).
    let isa_vec = words_to_bytes(&[
        0xD742_0004,
        0 | ((256 + 0) << 9), // v_interp_p1ll_f16 v4, v0, attr0.x
        0xD75A_0004,
        0 | ((256 + 1) << 9) | ((256 + 4) << 18), // v_interp_p2_f16 v4, v1, attr0.x, v4
        0xF800_080F,                              // exp mrt0, v4, v4, v4, v4 done
        0x0404_0404,
        S_ENDPGM,
    ]);
    let dec_vec = gfx10::decode(&isa_vec).expect("decode f16 vec");
    let prog_vec = ir::build(&isa_vec, false, 256).expect("ir f16 vec");
    let reads_vec = collect_real_source_reads_inner(
        &prog_vec,
        &dec_vec,
        isa_vec.len(),
        ShaderStage::Fragment,
        &[],
        &covered,
    );
    let (inputs_vec, hw_vec) = derive_stage_inputs_with_hw_vgprs(
        &prog_vec,
        &container,
        ShaderStage::Fragment,
        &reads_vec.vgprs,
        &reads_vec.sgprs,
        None,
        &unpacked_stub,
    )
    .expect("derive f16 vec inputs");
    assert_eq!(hw_vec, Some(2));
    assert!(inputs_vec.iter().any(|(_, i)| matches!(
        i,
        Input::Barycentric {
            kind: Barycentric::PerspectiveCenter,
            index: 0
        }
    )));
    assert!(inputs_vec.iter().any(|(_, i)| matches!(
        i,
        Input::Barycentric {
            kind: Barycentric::PerspectiveCenter,
            index: 1
        }
    )));

    // 2. Literal/inline src[1] on v_interp_p1ll_f16 / v_interp_p1lv_f16 / v_interp_p2_f16
    //    must contribute NO barycentric VGPRs.
    let isa_lit = words_to_bytes(&[
        0xD742_0004,
        0 | (240 << 9), // v_interp_p1ll_f16 v4, 0.5, attr0.x
        0xD75A_0004,
        0 | (255 << 9) | ((256 + 4) << 18), // v_interp_p2_f16 v4, 0.25, attr0.x, v4
        0x3E80_0000,
        0xD743_0006,
        (0 | (1 << 8)) | (240 << 9) | (255 << 18), // v_interp_p1lv_f16 v6, 0.5, attr0.x.hi, 1.0h
        0x3C00_3C00,
        0xF800_080F,
        0x0606_0404,
        S_ENDPGM,
    ]);
    let dec_lit = gfx10::decode(&isa_lit).expect("decode f16 lit");
    let prog_lit = ir::build(&isa_lit, false, 256).expect("ir f16 lit");
    let reads_lit = collect_real_source_reads_inner(
        &prog_lit,
        &dec_lit,
        isa_lit.len(),
        ShaderStage::Fragment,
        &[],
        &covered,
    );
    let (inputs_lit, hw_lit) = derive_stage_inputs_with_hw_vgprs(
        &prog_lit,
        &container,
        ShaderStage::Fragment,
        &reads_lit.vgprs,
        &reads_lit.sgprs,
        None,
        &unpacked_stub,
    )
    .expect("literal f16 barycentrics should contribute no VGPRs");
    assert!(inputs_lit.is_empty());
    assert_eq!(hw_lit, Some(0));
}

#[test]
fn proven_scratch_sgpr_fixpoint_accepts_phi_scratch_and_rejects_uncovered() {
    let s_mov_imm = |dst: u32, imm: u32| -> u32 { 0xBE80_0300 | (dst << 16) | (128 + imm) };
    let s_add =
        |dst: u32, src0: u32, src1: u32| -> u32 { 0x8000_0000 | (dst << 16) | (src1 << 8) | src0 };

    let mut covered = [false; FIRST_SPECIAL_SGPR as usize];
    for c in 0..4usize {
        covered[c] = true;
    }
    let init = compute_initialized_sgprs(&covered, Some(16));
    assert_eq!(init, Some(16));
    assert_eq!(
        compute_initialized_sgprs(&[false; FIRST_SPECIAL_SGPR as usize], None),
        None
    );

    // 1. Conditional phi scratch SGPR s37 (>= 16, local write, no direct read).
    let isa_phi = words_to_bytes(&[
        0x7D88_0084,        // [0] v_cmp_gt_u32 vcc, 4, v0
        0xBF88_0001,        // [1] s_cbranch_execz +1 -> [3]
        s_mov_imm(37, 1),   // [2] s_mov_b32 s37, 1
        s_add(38, 37, 129), // [3] s_add_u32 s38, s37, 1
        S_ENDPGM,
    ]);
    let dec_phi = gfx10::decode(&isa_phi).expect("decode sgpr phi");
    let prog_phi = ir::build(&isa_phi, false, 256).expect("ir sgpr phi");
    let reads_phi = collect_real_source_reads_with_init(
        &prog_phi,
        &dec_phi,
        isa_phi.len(),
        ShaderStage::Compute,
        &[],
        &covered,
        init,
    );
    assert!(reads_phi.sgprs.contains(&37));
    assert!(
        reads_phi.proven_scratch_sgprs.contains(&37),
        "s37 in conditional phi with local write must be proven scratch"
    );

    // Verify `build_root_layout_and_bindings_with_scratch` accepts s37 (both empty
    // user_data and with table1) while rejecting it without the scratch set.
    let unpacked_stub = UnpackedFssm {
        stage: Some(ShaderStage::Compute),
        xbch_version: XBCH_VERSION,
        fssm_version: FSSM_VERSION,
        body_len: 0,
        section_count: 0,
        code_off: 0,
        code_size: isa_phi.len(),
        code_end: isa_phi.len(),
        user_data: Vec::new(),
        table1: Vec::new(),
        raw: Vec::new(),
        isa: isa_phi.clone(),
    };
    let diag_ctx = FssmSgprDiagCtx {
        stage: ShaderStage::Compute,
        program: &prog_phi,
        unpacked: &unpacked_stub,
        swappc_skip: None,
        prim_skips: HashMap::new(),
        m0_other: None,
        suppress_diag: true,
    };
    let (root_block, bindings) = build_root_layout_and_bindings_with_scratch(
        &reads_phi.sgprs,
        &reads_phi.proven_scratch_sgprs,
        &[],
        &[],
        None,
        &diag_ctx,
    )
    .expect("root layout must accept proven-scratch SGPR s37");
    assert!(bindings.is_empty());
    assert!(
        build_root_layout_and_bindings(&reads_phi.sgprs, &[], &[], None, &diag_ctx).is_err(),
        "root layout without proven_scratch_sgprs must fail closed"
    );

    // With Gantry repinned to 2ddc395 (`Io::initialized_sgprs` -> `OpUndef`),
    // emitting the proven-scratch SGPR s37 (>= 16) succeeds and validates.
    let io_probe = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: init,
    };
    let module = emit_compute_root_with(
        &prog_phi,
        &io_probe,
        &root_block,
        &bindings,
        [1, 1, 1],
        0,
        EmitOptions::default(),
    )
    .expect("Gantry 2ddc395 lowers Io::initialized_sgprs scratch SGPR s37 to OpUndef");
    assert_eq!(module.words[0], crate::shader::SPIRV_MAGIC);
    validate_spirv_if_available(&module.words);

    // 2. Same pattern on s15 (below initialized_sgprs=16) must NOT be proven scratch.
    let isa_low_s = words_to_bytes(&[
        0xBF85_0001,        // [0] s_cbranch_scc1 +1 -> [2]
        s_mov_imm(15, 1),   // [1] s_mov_b32 s15, 1
        s_add(38, 15, 129), // [2] s_add_u32 s38, s15, 1
        S_ENDPGM,
    ]);
    let dec_low_s = gfx10::decode(&isa_low_s).expect("decode low sgpr");
    let prog_low_s = ir::build(&isa_low_s, false, 256).expect("ir low sgpr");
    let reads_low_s = collect_real_source_reads_with_init(
        &prog_low_s,
        &dec_low_s,
        isa_low_s.len(),
        ShaderStage::Compute,
        &[],
        &covered,
        init,
    );
    assert!(reads_low_s.sgprs.contains(&15));
    assert!(!reads_low_s.proven_scratch_sgprs.contains(&15));

    // 3. Unconditional direct read of s37 (even with a later local write) must NOT be proven scratch.
    let isa_direct_s = words_to_bytes(&[
        s_add(38, 37, 129), // [0] direct read of entry s37
        s_mov_imm(37, 1),   // [1] later local write
        S_ENDPGM,
    ]);
    let dec_direct_s = gfx10::decode(&isa_direct_s).expect("decode direct sgpr");
    let prog_direct_s = ir::build(&isa_direct_s, false, 256).expect("ir direct sgpr");
    let reads_direct_s = collect_real_source_reads_with_init(
        &prog_direct_s,
        &dec_direct_s,
        isa_direct_s.len(),
        ShaderStage::Compute,
        &[],
        &covered,
        init,
    );
    assert!(reads_direct_s.sgprs.contains(&37));
    assert!(!reads_direct_s.proven_scratch_sgprs.contains(&37));

    // 4. Multi-hop nested phi on s38 (>= 16, local write in inner branch) IS proven scratch.
    let isa_multi = words_to_bytes(&[
        0xBF85_0003,        // [0] -> [4]
        0xBF85_0001,        // [1] -> [3]
        s_mov_imm(38, 2),   // [2] s_mov_b32 s38, 2
        S_NOP_0,            // [3] inner merge
        s_add(39, 38, 129), // [4] outer merge reads multi-hop phi s38
        S_ENDPGM,
    ]);
    let dec_multi = gfx10::decode(&isa_multi).expect("decode multi-hop sgpr");
    let prog_multi = ir::build(&isa_multi, false, 256).expect("ir multi-hop sgpr");
    let reads_multi = collect_real_source_reads_with_init(
        &prog_multi,
        &dec_multi,
        isa_multi.len(),
        ShaderStage::Compute,
        &[],
        &covered,
        init,
    );
    assert!(reads_multi.sgprs.contains(&38));
    assert!(
        reads_multi.proven_scratch_sgprs.contains(&38),
        "multi-hop phi scratch s38 must be proven scratch"
    );

    // 5. Pure phi cycle on s37 with no local write must NOT be proven scratch.
    let isa_cycle_s = words_to_bytes(&[
        S_NOP_0,            // [0] entry block
        S_NOP_0,            // [1] loop header
        0xBF89_FFFE,        // [2] s_cbranch_execnz -2 -> [1]
        s_add(39, 37, 129), // [3] reads s37
        S_ENDPGM,
    ]);
    let dec_cycle_s = gfx10::decode(&isa_cycle_s).expect("decode cycle sgpr");
    let prog_cycle_s = ir::build(&isa_cycle_s, false, 256).expect("ir cycle sgpr");
    let reads_cycle_s = collect_real_source_reads_with_init(
        &prog_cycle_s,
        &dec_cycle_s,
        isa_cycle_s.len(),
        ShaderStage::Compute,
        &[],
        &covered,
        init,
    );
    assert!(reads_cycle_s.sgprs.contains(&37));
    assert!(!reads_cycle_s.proven_scratch_sgprs.contains(&37));

    // 6. With `initialized_sgprs == None`, no SGPR is proven scratch.
    let reads_no_init = collect_real_source_reads_with_init(
        &prog_phi,
        &dec_phi,
        isa_phi.len(),
        ShaderStage::Compute,
        &[],
        &covered,
        None,
    );
    assert!(reads_no_init.proven_scratch_sgprs.is_empty());

    // 7. Table 1 path: covered s0 + proven-scratch s37 succeeds; uncovered s20 fails.
    let table1 = [FssmTable1Entry::Constants {
        root_dword_offset: 0,
        dword_count: 1,
        param_index: 0,
        sgpr_start: 0,
    }];
    let mut sgprs_t1_ok = BTreeSet::new();
    sgprs_t1_ok.insert(0);
    sgprs_t1_ok.insert(37);
    let mut scratch_37 = BTreeSet::new();
    scratch_37.insert(37);
    let (_, bindings_t1) = build_root_layout_and_bindings_with_scratch(
        &sgprs_t1_ok,
        &scratch_37,
        &[],
        &table1,
        None,
        &diag_ctx,
    )
    .expect("table1 root layout must accept covered s0 + proven-scratch s37");
    assert_eq!(bindings_t1.len(), 1);
    assert_eq!(bindings_t1[0].0, 0);

    let mut sgprs_t1_bad = sgprs_t1_ok.clone();
    sgprs_t1_bad.insert(20);
    assert!(
        build_root_layout_and_bindings_with_scratch(
            &sgprs_t1_bad,
            &scratch_37,
            &[],
            &table1,
            None,
            &diag_ctx,
        )
        .is_err(),
        "table1 root layout must reject genuinely uncovered s20"
    );
}

fn enc_interp_p1ll_f16(dst: u32, i_reg: u32, row: u32, chan: u32) -> [u32; 2] {
    [
        0xD742_0000 | dst,
        (row | (chan << 6)) | ((256 + i_reg) << 9),
    ]
}

fn enc_interp_p1lv_f16(
    dst: u32,
    i_reg: u32,
    row: u32,
    chan: u32,
    s2_reg: u32,
    hi: u32,
) -> [u32; 2] {
    [
        0xD743_0000 | dst,
        (row | (chan << 6) | (hi << 8)) | ((256 + i_reg) << 9) | ((256 + s2_reg) << 18),
    ]
}

fn enc_interp_p2_f16(dst: u32, j_reg: u32, row: u32, chan: u32, p1_reg: u32) -> [u32; 2] {
    [
        0xD75A_0000 | dst,
        (row | (chan << 6)) | ((256 + j_reg) << 9) | ((256 + p1_reg) << 18),
    ]
}

fn enc_interp_p1_f32(dst: u32, i_reg: u32, row: u32, chan: u32) -> u32 {
    0xC800_0000 | (dst << 18) | (row << 10) | (chan << 8) | i_reg
}

fn enc_interp_p2_f32(dst: u32, j_reg: u32, row: u32, chan: u32) -> u32 {
    0xC801_0000 | (dst << 18) | (row << 10) | (chan << 8) | j_reg
}

fn enc_interp_mov_f32(dst: u32, row: u32, chan: u32) -> u32 {
    0xC802_0000 | (dst << 18) | (row << 10) | (chan << 8) | 2
}

fn enc_exp(target: u32, en: u32, compr: bool, done: bool, v: [u32; 4]) -> [u32; 2] {
    [
        0xF800_0000 | (u32::from(done) << 11) | (u32::from(compr) << 10) | (target << 4) | en,
        v[0] | (v[1] << 8) | (v[2] << 16) | (v[3] << 24),
    ]
}

fn collect_spirv_io_locations(words: &[u32], storage_class: u32) -> Vec<u32> {
    let mut vars = HashSet::new();
    let mut locs = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = words[i] & 0xFFFF;
        if op == 59 && wc >= 4 && words[i + 3] == storage_class {
            vars.insert(words[i + 2]);
        }
        i += wc.max(1);
    }
    i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = words[i] & 0xFFFF;
        // OpDecorate %target Location <loc>
        if op == 71 && wc >= 4 && words[i + 2] == 30 && vars.contains(&words[i + 1]) {
            locs.push(words[i + 3]);
        }
        i += wc.max(1);
    }
    locs.sort_unstable();
    locs.dedup();
    locs
}

#[test]
fn param_widths_inference_covers_f16_split_mixed_conflict_and_limits() {
    use gfx10_spv::spirv::check_param_link;

    let infer = |words: &[u32], stage: ShaderStage| {
        let bytes = words_to_bytes(words);
        let decoded = gfx10::decode(&bytes).expect("decode synthetic isa");
        infer_param_widths_from_decoded(&decoded, false, stage)
    };

    // 1. Non-split f16 channels 0..=1.
    let mut non_split = Vec::new();
    non_split.extend_from_slice(&enc_interp_p1ll_f16(4, 0, 0, 0));
    non_split.extend_from_slice(&enc_interp_p2_f16(4, 1, 0, 0, 4));
    non_split.extend_from_slice(&enc_interp_p1ll_f16(5, 0, 0, 1));
    non_split.extend_from_slice(&enc_interp_p2_f16(5, 1, 0, 1, 5));
    non_split.push(S_ENDPGM);
    let spec_ns = infer(&non_split, ShaderStage::Fragment).expect("non-split f16");
    assert!(spec_ns.has_half());
    assert_eq!(spec_ns.half_mask(0), 0x3);
    assert_eq!(spec_ns.used_dwords_mask(0), 0x3);
    let w_ns = spec_ns.to_gfx10_param_widths().expect("pack non-split");
    assert_eq!(w_ns.primary_location(0), 0);
    assert!(!w_ns.is_split_half(0));

    // 2. Split f16 channels 2..=3.
    let mut split = Vec::new();
    split.extend_from_slice(&enc_interp_p1ll_f16(4, 0, 0, 2));
    split.extend_from_slice(&enc_interp_p2_f16(4, 1, 0, 2, 4));
    split.extend_from_slice(&enc_interp_p1ll_f16(5, 0, 0, 3));
    split.extend_from_slice(&enc_interp_p2_f16(5, 1, 0, 3, 5));
    split.push(S_ENDPGM);
    let spec_sp = infer(&split, ShaderStage::Fragment).expect("split f16");
    assert_eq!(spec_sp.half_mask(0), 0xC);
    assert_eq!(spec_sp.used_dwords_mask(0), 0xC);
    let w_sp = spec_sp.to_gfx10_param_widths().expect("pack split");
    assert_eq!(w_sp.primary_location(0), 0);
    assert_eq!(w_sp.split_location(0), Some(1));

    // 3. Mixed f16/f32 in the same row (ch0 f16, ch1 f32, ch2 f16) splits cleanly.
    let mut mixed = Vec::new();
    mixed.extend_from_slice(&enc_interp_p1ll_f16(4, 0, 0, 0));
    mixed.extend_from_slice(&enc_interp_p2_f16(4, 1, 0, 0, 4));
    mixed.push(enc_interp_p1_f32(5, 0, 0, 1));
    mixed.push(enc_interp_p2_f32(5, 1, 0, 1));
    mixed.extend_from_slice(&enc_interp_p1ll_f16(6, 0, 0, 2));
    mixed.extend_from_slice(&enc_interp_p2_f16(6, 1, 0, 2, 6));
    mixed.push(S_ENDPGM);
    let spec_mix = infer(&mixed, ShaderStage::Fragment).expect("mixed f16/f32 row");
    assert_eq!(spec_mix.half_mask(0), 0x5);
    assert_eq!(spec_mix.used_dwords_mask(0), 0x7);
    let w_mix = spec_mix.to_gfx10_param_widths().expect("pack mixed");
    assert_eq!(w_mix.primary_location(0), 0);
    assert_eq!(w_mix.split_location(0), Some(1));
    assert!(check_param_link(&w_mix, &w_mix, &[0]).is_ok());

    // 4. v_interp_p1lv_f16 marks channel half, and v_interp_mov_f32 on same channel does NOT conflict.
    let mut mov_ok = Vec::new();
    mov_ok.extend_from_slice(&enc_interp_p1lv_f16(4, 0, 1, 0, 2, 0));
    mov_ok.push(enc_interp_mov_f32(5, 1, 0));
    mov_ok.push(S_ENDPGM);
    let spec_mov = infer(&mov_ok, ShaderStage::Fragment).expect("p1lv + mov same channel");
    assert_eq!(spec_mov.half_mask(1), 0x1);
    assert_eq!(spec_mov.used_dwords_mask(1), 0x1);

    // 5. Same-channel f16/f32 conflict fails closed in both orders.
    let mut conflict_a = Vec::new();
    conflict_a.extend_from_slice(&enc_interp_p1ll_f16(4, 0, 0, 1));
    conflict_a.push(enc_interp_p1_f32(5, 0, 0, 1));
    conflict_a.push(S_ENDPGM);
    assert!(matches!(
        infer(&conflict_a, ShaderStage::Fragment),
        Err(ShaderBridgeError::Unsupported(_))
    ));
    let mut conflict_b = Vec::new();
    conflict_b.push(enc_interp_p2_f32(5, 1, 0, 1));
    conflict_b.extend_from_slice(&enc_interp_p2_f16(4, 1, 0, 1, 4));
    conflict_b.push(S_ENDPGM);
    assert!(matches!(
        infer(&conflict_b, ShaderStage::Fragment),
        Err(ShaderBridgeError::Unsupported(_))
    ));

    // 6. All-f32 shaders stay on ParamWidths::default().
    let all_f32 = [
        enc_interp_p1_f32(4, 0, 0, 0),
        enc_interp_p2_f32(4, 1, 0, 0),
        enc_interp_mov_f32(5, 3, 2),
        S_ENDPGM,
    ];
    let spec_f32 = infer(&all_f32, ShaderStage::Fragment).expect("all f32");
    assert!(!spec_f32.has_half());
    assert_eq!(
        spec_f32.to_gfx10_param_widths().expect("default widths"),
        ParamWidths::default()
    );

    // 7. >32 Vulkan locations fails closed cleanly.
    let mut rows: Vec<(u8, u8, u8)> = (0..32u8).map(|r| (r, 0, 0x1)).collect();
    rows[0] = (0, 0xF, 0xF); // split -> 33 total locations
    let over_limit = ParamWidthsSpec::from_rows(rows).expect("valid row masks");
    assert!(matches!(
        over_limit.to_gfx10_param_widths(),
        Err(ShaderBridgeError::Gfx10Spv(_))
    ));
}

#[test]
fn param_widths_vs_ps_pairing_end_to_end_and_cache_isolation() {
    use crate::dxbc::parse_dxbc_container;
    use crate::shader::ShaderCache;
    use gfx10_spv::spirv::check_param_link;

    let v_mov_imm = |dst: u32, imm: u32| -> u32 { 0x7E00_0200 | (dst << 17) | (128 + imm) };

    // VS: exports pos0, compr param0 (dword 0 half), and plain f32 param2 (after gap row 1).
    let mut vs_isa = vec![v_mov_imm(4, 0), v_mov_imm(5, 1)];
    vs_isa.extend_from_slice(&enc_exp(32 + 0, 0b0011, true, false, [4, 4, 0, 0]));
    vs_isa.extend_from_slice(&enc_exp(32 + 2, 0b0001, false, false, [5, 0, 0, 0]));
    vs_isa.extend_from_slice(&enc_exp(12, 0xF, false, true, [4, 4, 4, 4]));
    vs_isa.push(S_ENDPGM);
    let (vs_dxbc, _) = build_synthetic_nobc_dxbc(ShaderStage::Vertex, &vs_isa, &[], &[]);

    // PS: reads attr0.x (f16) and attr2.x (f32).
    let mut ps_isa = Vec::new();
    ps_isa.extend_from_slice(&enc_interp_p1ll_f16(4, 0, 0, 0));
    ps_isa.extend_from_slice(&enc_interp_p2_f16(4, 1, 0, 0, 4));
    ps_isa.push(enc_interp_p1_f32(5, 0, 2, 0));
    ps_isa.push(enc_interp_p2_f32(5, 1, 2, 0));
    ps_isa.extend_from_slice(&enc_exp(0, 0xF, false, true, [4, 5, 5, 5]));
    ps_isa.push(S_ENDPGM);
    let (ps_dxbc, _) = build_synthetic_nobc_dxbc(
        ShaderStage::Fragment,
        &ps_isa,
        &[],
        &[("SV_Target", 0, 3, 0, 0xF, 0xF)],
    );

    let ps_c = parse_dxbc_container(&ps_dxbc).expect("parse ps");
    let ps_res = compile_nobc_fssm_to_spirv_with_options_meta(
        &ps_c,
        ps_c.dxil_bytes.unwrap(),
        ShaderStage::Fragment,
        None,
        ShaderCompileOptions::default(),
    )
    .expect("compile f16 ps");
    validate_spirv_if_available(&ps_res.words);
    let ps_pw = ps_res.param_widths.expect("ps param widths known");
    assert_eq!(ps_pw.half_mask(0), 0x1);
    assert_eq!(ps_pw.half_mask(2), 0x0);

    let vs_c = parse_dxbc_container(&vs_dxbc).expect("parse vs");
    let vs_res = compile_nobc_fssm_to_spirv_with_options_meta(
        &vs_c,
        vs_c.dxil_bytes.unwrap(),
        ShaderStage::Vertex,
        None,
        ShaderCompileOptions {
            param_widths: Some(ps_pw),
            ..ShaderCompileOptions::default()
        },
    )
    .expect("compile paired vs");
    validate_spirv_if_available(&vs_res.words);
    let vs_pw = vs_res.param_widths.expect("vs param widths known");
    let ps_gfx = ps_pw.to_gfx10_param_widths().expect("ps gfx widths");
    let vs_gfx = vs_pw.to_gfx10_param_widths().expect("vs gfx widths");
    assert_eq!(ps_gfx, vs_gfx);
    assert!(check_param_link(&vs_gfx, &ps_gfx, &[0, 2]).is_ok());
    // StorageClass Output = 3, Input = 1.
    assert_eq!(collect_spirv_io_locations(&vs_res.words, 3), vec![0, 1]);
    assert_eq!(collect_spirv_io_locations(&ps_res.words, 1), vec![0, 1]);

    // Cache-key isolation: differing ParamWidthsSpec values on identical VS bytecode
    // create distinct entries, while default/all-f32 specs share the legacy key.
    let cache = ShaderCache::new();
    let k_none = cache
        .get_or_compile_with_root_options_and_budget(
            &vs_dxbc,
            ShaderStage::Vertex,
            None,
            ShaderCompileOptions::default(),
            0,
        )
        .expect("vs none");
    assert!(!k_none.cache_hit);
    let all_f32_spec = ParamWidthsSpec::from_rows([(0, 0, 0xF)]).unwrap();
    let k_f32 = cache
        .get_or_compile_with_root_options_and_budget(
            &vs_dxbc,
            ShaderStage::Vertex,
            None,
            ShaderCompileOptions {
                param_widths: Some(all_f32_spec),
                ..ShaderCompileOptions::default()
            },
            0,
        )
        .expect("vs all-f32 hits legacy key");
    assert!(
        k_f32.cache_hit,
        "all-f32 spec must preserve legacy cache key"
    );

    let spec_a = ParamWidthsSpec::from_rows([(0, 0x1, 0x1), (2, 0x0, 0x1)]).unwrap();
    let spec_b = ParamWidthsSpec::from_rows([(0, 0x1, 0x1), (1, 0x0, 0x1), (2, 0x0, 0x1)]).unwrap(); // shifts row 2 to loc 2!
    let mut spec_a_dirty = spec_a;
    spec_a_dirty.rows[10] = 0xFF; // unused row byte ignored by canonicalized()

    let res_a = cache
        .get_or_compile_with_root_options_and_budget(
            &vs_dxbc,
            ShaderStage::Vertex,
            None,
            ShaderCompileOptions {
                param_widths: Some(spec_a),
                ..ShaderCompileOptions::default()
            },
            0,
        )
        .expect("vs spec_a");
    let res_a_dirty = cache
        .get_or_compile_with_root_options_and_budget(
            &vs_dxbc,
            ShaderStage::Vertex,
            None,
            ShaderCompileOptions {
                param_widths: Some(spec_a_dirty),
                ..ShaderCompileOptions::default()
            },
            0,
        )
        .expect("vs spec_a_dirty hits canonical key");
    let res_b = cache
        .get_or_compile_with_root_options_and_budget(
            &vs_dxbc,
            ShaderStage::Vertex,
            None,
            ShaderCompileOptions {
                param_widths: Some(spec_b),
                ..ShaderCompileOptions::default()
            },
            0,
        )
        .expect("vs spec_b");
    assert!(!res_a.cache_hit);
    assert!(res_a_dirty.cache_hit);
    assert!(!res_b.cache_hit);
    assert_eq!(cache.len(), 3);
    assert_eq!(collect_spirv_io_locations(&res_a.words, 3), vec![0, 1]);
    assert_eq!(collect_spirv_io_locations(&res_b.words, 3), vec![0, 2]);
}

fn make_synthetic_psv0_mesh(
    group_shared_bytes: u32,
    max_verts: u16,
    max_prims: u16,
    threads: [u32; 3],
) -> Vec<u8> {
    let info_size = 48usize;
    let mut buf = vec![0u8; 4 + info_size];
    buf[0..4].copy_from_slice(&(info_size as u32).to_le_bytes());
    buf[4..8].copy_from_slice(&group_shared_bytes.to_le_bytes());
    buf[16..18].copy_from_slice(&max_verts.to_le_bytes());
    buf[18..20].copy_from_slice(&max_prims.to_le_bytes());
    buf[4 + 0x18] = 13; // Mesh
    buf[4 + 0x1A] = 0; // sig_prim_vectors
    buf[4 + 0x1B] = 2; // Triangle
    buf[4 + 0x24..4 + 0x28].copy_from_slice(&threads[0].to_le_bytes());
    buf[4 + 0x28..4 + 0x2C].copy_from_slice(&threads[1].to_le_bytes());
    buf[4 + 0x2C..4 + 0x30].copy_from_slice(&threads[2].to_le_bytes());
    buf
}

fn build_synthetic_mesh_nobc_dxbc(
    isa_words: &[u32],
    psv0: Option<&[u8]>,
    user_data_entries: &[FssmUserDataEntry],
) -> Vec<u8> {
    use std::io::Write as _;

    use flate2::Compression;
    use flate2::write::ZlibEncoder;

    let isa = words_to_bytes(isa_words);
    let code_off = FSSM_USER_DATA_HEADER_BYTES;
    let code_size = isa.len();
    let code_end = code_off + code_size;
    let ud_off = if user_data_entries.is_empty() {
        FSSM_NO_USER_DATA_OFFSET
    } else {
        code_end as u32
    };
    let ud_bytes = user_data_entries.len() * FSSM_USER_DATA_ENTRY_BYTES;
    let total_fssm = code_end + ud_bytes;
    let mut fssm = vec![0u8; total_fssm];
    fssm[0x00..0x04].copy_from_slice(&FSSM_MAGIC);
    fssm[0x04..0x08].copy_from_slice(&FSSM_VERSION.to_le_bytes());
    fssm[0x08..0x0C].copy_from_slice(&((total_fssm - 16) as u32).to_le_bytes());
    fssm[0x10..0x14].copy_from_slice(&3u32.to_le_bytes());
    fssm[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
    fssm[0xC8..0xCC].copy_from_slice(&(code_size as u32).to_le_bytes());
    fssm[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
    fssm[0xF0..0xF4].copy_from_slice(&ud_off.to_le_bytes());
    fssm[0xFC..0x100].copy_from_slice(&(user_data_entries.len() as u32).to_le_bytes());
    fssm[code_off..code_end].copy_from_slice(&isa);
    for (i, e) in user_data_entries.iter().enumerate() {
        let base = code_end + i * FSSM_USER_DATA_ENTRY_BYTES;
        fssm[base..base + 4].copy_from_slice(&e.param_index.to_le_bytes());
        fssm[base + 4..base + 8].copy_from_slice(&e.dword_count.to_le_bytes());
        fssm[base + 8..base + 12].copy_from_slice(&e.root_dword_offset.to_le_bytes());
        fssm[base + 12..base + 16].copy_from_slice(&e.sgpr_start.to_le_bytes());
        fssm[base + 16..base + 20].copy_from_slice(&e.flags.to_le_bytes());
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

    let program_version = (13u32 << 16) | (6u32 << 4);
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

    let mut chunks: Vec<(&[u8; 4], Vec<u8>)> = vec![(b"DXIL", dxil)];
    if let Some(psv) = psv0 {
        chunks.push((b"PSV0", psv.to_vec()));
    }
    let header_len = 32 + 4 * chunks.len();
    let mut body = Vec::new();
    let mut offsets = Vec::new();
    for (fourcc, payload) in &chunks {
        offsets.push((header_len + body.len()) as u32);
        body.extend_from_slice(*fourcc);
        body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        body.extend_from_slice(payload);
    }
    let total_len = header_len + body.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0u8; 20]);
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    for off in offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    out.extend_from_slice(&body);
    out
}

fn minimal_mesh_triangle_isa() -> Vec<u32> {
    vec![
        0xBEFC_03FF,
        0x0000_1003, // s_mov_b32 m0, (1 << 12) | 3
        0xBF90_0009, // s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)
        0x7E00_02FF,
        0x0002_0100, // v_mov_b32 v0, packed triangle indices (0, 1, 2)
        0x7E02_02FF,
        0x3F80_0000, // v_mov_b32 v1, 1.0f
        0xF800_0141,
        0x0000_0000, // exp prim v0, off, off, off en=1
        0xF800_08CF,
        0x0101_0101, // exp pos0 v1, v1, v1, v1 done en=0xF
        S_ENDPGM,
    ]
}

fn spirv_has_exec_model(words: &[u32], expected_model: u32) -> bool {
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = words[i] & 0xFFFF;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if op == 15 && wc >= 2 && words[i + 1] == expected_model {
            return true;
        }
        i += wc;
    }
    false
}

#[test]
fn nobc_fssm_mesh_triangle_compiles_and_round_trips_disk_cache() {
    let isa = minimal_mesh_triangle_isa();
    let psv0 = make_synthetic_psv0_mesh(0, 3, 1, [32, 1, 1]);
    let dxbc = build_synthetic_mesh_nobc_dxbc(&isa, Some(&psv0), &[]);
    let container = crate::dxbc::parse_dxbc_container(&dxbc).expect("parse mesh dxbc");
    let dxil = container.dxil_bytes.expect("dxil chunk");

    let compiled = compile_nobc_fssm_to_spirv_with_meta(&container, dxil, ShaderStage::Mesh, None)
        .expect("compile synthetic triangle mesh shader");
    assert_eq!(compiled.words[0], crate::SPIRV_MAGIC);
    assert!(
        spirv_has_exec_model(&compiled.words, 5365),
        "expected OpEntryPoint MeshEXT (5365)"
    );

    // Verify shader disk cache round-trips ShaderStage::Mesh (stage_key == 4).
    let dir = std::env::temp_dir().join(format!("nyxia-mesh-cache-rt-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let cache_path = dir.join("mesh.spvcache");

    let cache = crate::shader::ShaderCache::new();
    let first = cache
        .get_or_compile_with_root_options_and_budget(
            &dxbc,
            ShaderStage::Mesh,
            None,
            ShaderCompileOptions::default(),
            0,
        )
        .expect("compile mesh into cache");
    assert!(!first.cache_hit);
    cache.save_to_path(&cache_path).expect("save mesh cache");

    let (reloaded, outcome) = crate::shader::ShaderCache::load_from_path(&cache_path);
    assert_eq!(
        outcome.status,
        crate::shader_disk_cache::ShaderDiskCacheLoadStatus::Loaded
    );
    let second = reloaded
        .get_or_compile_with_root_options_and_budget(
            &dxbc,
            ShaderStage::Mesh,
            None,
            ShaderCompileOptions::default(),
            0,
        )
        .expect("mesh cache hit after reload");
    assert!(second.cache_hit);
    assert_eq!(second.words, first.words);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn nobc_fssm_mesh_fail_closed_cases_and_hdr_diag() {
    let isa = minimal_mesh_triangle_isa();
    let psv0 = make_synthetic_psv0_mesh(0, 3, 1, [32, 1, 1]);

    // 1. Missing PSV0 fails closed.
    let no_psv = build_synthetic_mesh_nobc_dxbc(&isa, None, &[]);
    let c_no_psv = crate::dxbc::parse_dxbc_container(&no_psv).expect("parse");
    assert!(matches!(
        compile_nobc_fssm_to_spirv_with_meta(
            &c_no_psv,
            c_no_psv.dxil_bytes.unwrap(),
            ShaderStage::Mesh,
            None,
        ),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM mesh missing PSV0 metadata"
        ))
    ));

    // 2. user_data overlapping hardware s3 (MergedWaveInfo) fails closed.
    let ud_s3 = [FssmUserDataEntry {
        param_index: 0,
        dword_count: 2,
        root_dword_offset: 0,
        sgpr_start: 2, // covers s2..=s3
        flags: 0,
    }];
    let s3_overlap = build_synthetic_mesh_nobc_dxbc(&isa, Some(&psv0), &ud_s3);
    let c_s3 = crate::dxbc::parse_dxbc_container(&s3_overlap).expect("parse");
    assert!(matches!(
        compile_nobc_fssm_to_spirv_with_meta(
            &c_s3,
            c_s3.dxil_bytes.unwrap(),
            ShaderStage::Mesh,
            None,
        ),
        Err(ShaderBridgeError::Malformed(
            "NOBC FSSM mesh user-data SGPR overlaps system SGPR"
        ))
    ));

    // 3. Unsupported export target (null = 9) fails closed.
    let bad_exp_isa = vec![
        0xBEFC_03FF,
        0x0000_1003,
        0xBF90_0009,
        0x7E00_02FF,
        0x0000_0000,
        0xF800_0891, // exp null (target 9) done en=1
        0x0000_0000,
        S_ENDPGM,
    ];
    let bad_exp = build_synthetic_mesh_nobc_dxbc(&bad_exp_isa, Some(&psv0), &[]);
    let c_bad_exp = crate::dxbc::parse_dxbc_container(&bad_exp).expect("parse");
    assert!(matches!(
        compile_nobc_fssm_to_spirv_with_meta(
            &c_bad_exp,
            c_bad_exp.dxil_bytes.unwrap(),
            ShaderStage::Mesh,
            None,
        ),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM unsupported exp target for stage"
        ))
    ));

    // 4. Bare direct read of unmapped entry VGPR (v4) passes `stage_io` (no longer
    //    rejected as "NOBC FSSM mesh VGPR input mapping unavailable") and fails closed
    //    downstream in `gfx10-spv` identically to `Compute`.
    let scratch_vgpr_isa = vec![
        0xBEFC_03FF,
        0x0000_1003,
        0xBF90_0009,
        0x7E00_0304, // v_mov_b32 v0, v4 (v4 is unmapped on mesh)
        0xF800_0141,
        0x0000_0000,
        0xF800_08CF,
        0x0000_0000,
        S_ENDPGM,
    ];
    let scratch_vgpr = build_synthetic_mesh_nobc_dxbc(&scratch_vgpr_isa, Some(&psv0), &[]);
    let c_scratch_vgpr = crate::dxbc::parse_dxbc_container(&scratch_vgpr).expect("parse");
    let err = compile_nobc_fssm_to_spirv_with_meta(
        &c_scratch_vgpr,
        c_scratch_vgpr.dxil_bytes.unwrap(),
        ShaderStage::Mesh,
        None,
    )
    .expect_err("bare direct v_mov of unmapped entry v4 must fail closed downstream");
    assert!(
        matches!(
            err,
            ShaderBridgeError::Gfx10Spv(gfx10_spv::ShaderError::Unsupported {
                offset: 12,
                what: "move source is not defined",
            })
        ),
        "expected downstream gfx10-spv refusal for unmapped v4, got {err:?}"
    );

    // 5. fssm_hdr_diag for mesh includes has_psv0, pre_hdr, hdr_04_10, hdr_nz, hdr_ext.
    let unpacked = unpack_nobc_fssm(c_no_psv.dxil_bytes.unwrap()).expect("unpack");
    let hdr = FssmDiagHeader::from_raw(
        &unpacked.raw,
        unpacked.section_count,
        unpacked.code_off,
        unpacked.code_end,
    );
    let diag_line =
        diag::format_fssm_mesh_hdr_diag("missing_psv0", hdr, &unpacked.raw, false, None);
    for needle in [
        "stage=mesh",
        "has_psv0=false",
        "pre_hdr=[",
        "hdr_04_10=[",
        "hdr_nz=[",
        "hdr_ext=[",
    ] {
        assert!(
            diag_line.contains(needle),
            "expected {needle:?} in {diag_line:?}"
        );
    }

    // 6. param_widths treats Mesh identically to Vertex for compressed exports.
    let compr_exp = Fields::Exp {
        target: 32,
        src: [
            Some(Operand::Vector { reg: 0, dwords: 1 }),
            None,
            Some(Operand::Vector { reg: 1, dwords: 1 }),
            None,
        ],
        done: false,
        compr: true,
        vm: false,
    };
    let vs_pw = infer_param_widths_from_fields([("exp", &compr_exp)], ShaderStage::Vertex).unwrap();
    let ms_pw = infer_param_widths_from_fields([("exp", &compr_exp)], ShaderStage::Mesh).unwrap();
    assert_eq!(ms_pw, vs_pw);
    assert!(ms_pw.has_half());

    // 7. Diag deduper bucket for Mesh is independent of Vertex/Fragment/Compute.
    let deduper: StagedDiagDeduper<u32> = StagedDiagDeduper::new(4);
    for i in 0..4 {
        assert!(deduper.try_acquire(Some(ShaderStage::Mesh), i));
    }
    assert!(deduper.is_full(Some(ShaderStage::Mesh)));
    assert!(!deduper.is_full(None));
    assert_eq!(stage_label(Some(ShaderStage::Mesh)), "mesh");
}

#[test]
fn nobc_fssm_mesh_reads_v5_mesh_group_input() {
    let isa = vec![
        0xBEFC_03FF,
        0x0000_1003, // s_mov_b32 m0, (1 << 12) | 3
        0xBF90_0009, // s_sendmsg MSG_GS_ALLOC_REQ
        0x7E00_02FF,
        0x0002_0100, // v_mov_b32 v0, packed triangle indices (0, 1, 2)
        0x7E02_0305, // v_mov_b32 v1, v5 (Input::MeshGroup)
        0xF800_0141,
        0x0000_0000, // exp prim v0, off, off, off en=1
        0xF800_08CF,
        0x0101_0101, // exp pos0 v1, v1, v1, v1 done en=0xF
        S_ENDPGM,
    ];
    let psv0 = make_synthetic_psv0_mesh(0, 3, 1, [32, 1, 1]);
    let dxbc = build_synthetic_mesh_nobc_dxbc(&isa, Some(&psv0), &[]);
    let container = crate::dxbc::parse_dxbc_container(&dxbc).expect("parse mesh dxbc");
    let dxil = container.dxil_bytes.expect("dxil chunk");

    let compiled = compile_nobc_fssm_to_spirv_with_meta(&container, dxil, ShaderStage::Mesh, None)
        .expect("mesh shader reading v5 MeshGroup should compile");
    assert_eq!(compiled.words[0], crate::SPIRV_MAGIC);
    assert!(
        spirv_has_exec_model(&compiled.words, 5365),
        "expected OpEntryPoint MeshEXT (5365)"
    );
    // Verify OpDecorate BuiltIn WorkgroupId (26) was emitted for v5 -> Input::MeshGroup.
    let has_workgroup_id = {
        let mut found = false;
        let mut i = 5usize;
        while i < compiled.words.len() {
            let wc = (compiled.words[i] >> 16) as usize;
            let op = compiled.words[i] & 0xFFFF;
            if wc == 0 || i + wc > compiled.words.len() {
                break;
            }
            if op == 71 && wc >= 4 && compiled.words[i + 2] == 11 && compiled.words[i + 3] == 26 {
                found = true;
                break;
            }
            i += wc;
        }
        found
    };
    assert!(
        has_workgroup_id,
        "expected BuiltIn WorkgroupId (26) for v5 -> Input::MeshGroup"
    );
}

#[test]
fn nobc_fssm_mesh_exec_guarded_scratch_vgprs_preserve_v5_mesh_group() {
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;

    // Branch-arm writes to v1..v4 and v6 merged at a join alongside v5 (MeshGroup).
    let isa = vec![
        0xBEFC_03FF,
        0x0000_1003, // s_mov_b32 m0, (1 << 12) | 3
        0xBF90_0009, // s_sendmsg MSG_GS_ALLOC_REQ
        0x7E00_02FF,
        0x0002_0100,               // v_mov_b32 v0, packed triangle indices (0, 1, 2)
        0xBF88_0005,               // s_cbranch_execz +5 -> join
        vop1(1, 1, 0xF2),          // v_mov_b32 v1, 1.0
        vop1(1, 2, 0xF2),          // v_mov_b32 v2, 1.0
        vop1(1, 3, 0xF2),          // v_mov_b32 v3, 1.0
        vop1(1, 4, 0xF2),          // v_mov_b32 v4, 1.0
        vop1(1, 6, 0xF2),          // v_mov_b32 v6, 1.0
        vop2(0x03, 7, 256 + 1, 5), // join: v_add_f32 v7, v1, v5 (MeshGroup)
        vop2(0x03, 7, 256 + 2, 7), // v_add_f32 v7, v2, v7
        vop2(0x03, 7, 256 + 3, 7), // v_add_f32 v7, v3, v7
        vop2(0x03, 7, 256 + 4, 7), // v_add_f32 v7, v4, v7
        vop2(0x03, 7, 256 + 6, 7), // v_add_f32 v7, v6, v7
        0xF800_0141,
        0x0000_0000, // exp prim v0, off, off, off en=1
        0xF800_08CF,
        0x0707_0707, // exp pos0 v7, v7, v7, v7 done en=0xF
        S_ENDPGM,
    ];
    let psv0 = make_synthetic_psv0_mesh(0, 3, 1, [32, 1, 1]);
    let dxbc = build_synthetic_mesh_nobc_dxbc(&isa, Some(&psv0), &[]);
    let container = crate::dxbc::parse_dxbc_container(&dxbc).expect("parse mesh dxbc");
    let dxil = container.dxil_bytes.expect("dxil chunk");

    let compiled = compile_nobc_fssm_to_spirv_with_meta(&container, dxil, ShaderStage::Mesh, None)
        .expect("mesh shader with EXEC-guarded scratch VGPRs and v5 should compile");
    assert_eq!(compiled.words[0], crate::SPIRV_MAGIC);
    assert!(
        spirv_has_exec_model(&compiled.words, 5365),
        "expected OpEntryPoint MeshEXT (5365)"
    );
    let has_workgroup_id = {
        let mut found = false;
        let mut i = 5usize;
        while i < compiled.words.len() {
            let wc = (compiled.words[i] >> 16) as usize;
            let op = compiled.words[i] & 0xFFFF;
            if wc == 0 || i + wc > compiled.words.len() {
                break;
            }
            if op == 71 && wc >= 4 && compiled.words[i + 2] == 11 && compiled.words[i + 3] == 26 {
                found = true;
                break;
            }
            i += wc;
        }
        found
    };
    assert!(
        has_workgroup_id,
        "expected BuiltIn WorkgroupId (26) for v5 -> Input::MeshGroup"
    );
    validate_spirv_if_available(&compiled.words);
}

#[test]
fn nobc_fssm_mesh_packed_preamble_strips_and_compiles_to_mesh_ext() {
    let with_preamble = |pre_hdr: [u32; 4]| -> Vec<u32> {
        let mut words = vec![
            pre_hdr[0],
            pre_hdr[1],
            pre_hdr[2],
            pre_hdr[3],
            (FSSM_PREAMBLE_RECORD_TAG << 16) | 0x0001,
            0,
            0,
            (FSSM_PREAMBLE_RECORD_TAG << 16) | 0x0002,
            0,
            0,
        ];
        words.extend(minimal_mesh_triangle_isa());
        words
    };

    let psv0 = make_synthetic_psv0_mesh(0, 3, 1, [32, 1, 1]);
    let plain_isa = minimal_mesh_triangle_isa();
    let plain_dxbc = build_synthetic_mesh_nobc_dxbc(&plain_isa, Some(&psv0), &[]);
    let plain_container = crate::dxbc::parse_dxbc_container(&plain_dxbc).expect("parse plain");
    let plain_compiled = compile_nobc_fssm_to_spirv_with_meta(
        &plain_container,
        plain_container.dxil_bytes.expect("dxil"),
        ShaderStage::Mesh,
        None,
    )
    .expect("compile plain mesh");

    let packed_hdr = [0x0211_0080, 0x0000_0008, 0, 0];
    let packed_words = with_preamble(packed_hdr);
    let dxbc = build_synthetic_mesh_nobc_dxbc(&packed_words, Some(&psv0), &[]);
    let container = crate::dxbc::parse_dxbc_container(&dxbc).expect("parse packed mesh dxbc");
    let dxil = container.dxil_bytes.expect("dxil chunk");

    let unpacked = unpack_nobc_fssm(dxil).expect("unpack packed mesh");
    assert_eq!(unpacked.isa, words_to_bytes(&plain_isa));

    let compiled = compile_nobc_fssm_to_spirv_with_meta(&container, dxil, ShaderStage::Mesh, None)
        .expect("compile synthetic mesh shader with packed preamble");
    assert_eq!(compiled.words[0], crate::SPIRV_MAGIC);
    assert!(
        spirv_has_exec_model(&compiled.words, 5365),
        "expected OpEntryPoint MeshEXT (5365)"
    );
    assert_eq!(compiled.words, plain_compiled.words);

    // Boundary values accepted for Mesh packed preambles.
    for ok_hdr in [
        [0x0211_0001, 0, 0, 0],
        [0x0211_0100, MAX_COMPUTE_PREAMBLE_DW2, 0, 0],
    ] {
        assert!(
            is_recognized_preamble_hdr(ok_hdr, Some(ShaderStage::Mesh)),
            "expected Mesh to accept {ok_hdr:#x?}"
        );
    }

    // Fail-closed rejection for malformed packed mesh preamble headers.
    for bad_hdr in [
        [0x0211_0000, 0x0000_0008, 0, 0],                  // low16 == 0
        [0x0211_0101, 0x0000_0008, 0, 0],                  // low16 > 256
        [0x0211_0080, MAX_COMPUTE_PREAMBLE_DW2 + 1, 0, 0], // dw1 > MAX_COMPUTE_PREAMBLE_DW2
        [0x0211_0080, 0x0000_0008, 1, 0],                  // dw2 != 0
        [0x0211_0080, 0x0000_0008, 0, 1],                  // dw3 != 0
    ] {
        assert!(
            !is_recognized_preamble_hdr(bad_hdr, Some(ShaderStage::Mesh)),
            "expected Mesh to reject {bad_hdr:#x?}"
        );
        let bad_words = with_preamble(bad_hdr);
        let bad_dxbc = build_synthetic_mesh_nobc_dxbc(&bad_words, Some(&psv0), &[]);
        let bad_container = crate::dxbc::parse_dxbc_container(&bad_dxbc).expect("parse bad mesh");
        assert!(
            matches!(
                compile_nobc_fssm_to_spirv_with_meta(
                    &bad_container,
                    bad_container.dxil_bytes.expect("dxil"),
                    ShaderStage::Mesh,
                    None,
                ),
                Err(ShaderBridgeError::Malformed(
                    "NOBC FSSM mesh preamble header unrecognized"
                ))
            ),
            "expected Malformed for bad packed mesh header {bad_hdr:#x?}"
        );
    }

    // Packed header pattern remains rejected for non-Mesh stages.
    for stage in [
        Some(ShaderStage::Compute),
        Some(ShaderStage::Vertex),
        Some(ShaderStage::Fragment),
        None,
    ] {
        assert!(
            !is_recognized_preamble_hdr(packed_hdr, stage),
            "expected {stage:?} to reject packed mesh preamble header"
        );
    }
}

fn build_synthetic_nobc_table1_dxbc(
    stage_kind: u32,
    isa_words: &[u32],
    psv0: Option<&[u8]>,
    t1_records: &[[u32; 5]],
) -> Vec<u8> {
    use std::io::Write as _;

    use flate2::Compression;
    use flate2::write::ZlibEncoder;

    let isa = words_to_bytes(isa_words);
    let (table_at, table) = super::param_map_tests::identity_linkage_table(isa_words);
    let code_off = if table.is_empty() {
        FSSM_USER_DATA_HEADER_BYTES
    } else {
        0x2c0
    };
    let code_size = isa.len();
    let code_end = code_off + code_size;
    let t1_bytes = t1_records.len() * FSSM_USER_DATA_ENTRY_BYTES;
    let ud_off = if t1_records.is_empty() {
        FSSM_NO_USER_DATA_OFFSET
    } else {
        (code_end + t1_bytes) as u32
    };
    let total_fssm = code_end + FSSM_TABLE1_CODE_END_BYTES + t1_bytes;
    let mut fssm = vec![0u8; total_fssm];
    fssm[0x00..0x04].copy_from_slice(&FSSM_MAGIC);
    fssm[0x04..0x08].copy_from_slice(&FSSM_VERSION.to_le_bytes());
    fssm[0x08..0x0C].copy_from_slice(&((total_fssm - 16) as u32).to_le_bytes());
    fssm[0x10..0x14].copy_from_slice(&3u32.to_le_bytes());
    fssm[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
    fssm[0xC8..0xCC].copy_from_slice(&(code_size as u32).to_le_bytes());
    fssm[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
    fssm[0xF0..0xF4].copy_from_slice(&ud_off.to_le_bytes());
    fssm[FSSM_T1_COUNT_OFFSET..FSSM_T1_COUNT_OFFSET + 4]
        .copy_from_slice(&(t1_records.len() as u32).to_le_bytes());
    fssm[code_off..code_end].copy_from_slice(&isa);
    if !table.is_empty() {
        fssm[table_at..table_at + table.len()].copy_from_slice(&table);
    }
    for i in 0..4 {
        let off = code_end + i * 4;
        fssm[off..off + 4].copy_from_slice(&S_CODE_END.to_le_bytes());
    }
    let t1_base = code_end + FSSM_TABLE1_CODE_END_BYTES;
    for (i, rec) in t1_records.iter().enumerate() {
        let base = t1_base + i * FSSM_USER_DATA_ENTRY_BYTES;
        for (j, word) in rec.iter().enumerate() {
            fssm[base + j * 4..base + j * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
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

    let program_version = (stage_kind << 16) | (6u32 << 4);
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

    let mut chunks: Vec<(&[u8; 4], Vec<u8>)> = vec![(b"DXIL", dxil)];
    if let Some(psv) = psv0 {
        chunks.push((b"PSV0", psv.to_vec()));
    }
    let header_len = 32 + 4 * chunks.len();
    let mut body = Vec::new();
    let mut offsets = Vec::new();
    for (fourcc, payload) in &chunks {
        offsets.push((header_len + body.len()) as u32);
        body.extend_from_slice(*fourcc);
        body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        body.extend_from_slice(payload);
    }
    let total_len = header_len + body.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0u8; 20]);
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    for off in offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    out.extend_from_slice(&body);
    out
}

#[test]
fn nobc_fssm_mesh_table1_applies_plus8_sgpr_bias_and_compiles_to_mesh_ext() {
    // Mesh ISA reading s16 (raw s8 + 8) and exporting it as pos0.xyzw.
    let isa = vec![
        0xBEFC_03FF,
        0x0000_1003, // s_mov_b32 m0, (1 << 12) | 3
        0xBF90_0009, // s_sendmsg MSG_GS_ALLOC_REQ
        0x7E00_02FF,
        0x0002_0100, // v_mov_b32 v0, packed triangle indices (0, 1, 2)
        0x7E02_0210, // v_mov_b32 v1, s16
        0xF800_0141,
        0x0000_0000, // exp prim v0, off, off, off en=1
        0xF800_08CF,
        0x0101_0101, // exp pos0 v1, v1, v1, v1 done en=0xF
        S_ENDPGM,
    ];
    let psv0 = make_synthetic_psv0_mesh(0, 3, 1, [32, 1, 1]);
    // Cover all 5 SGPR-bearing Table 1 kinds (dw0 in {0, 1, 3, 5, 6}),
    // StaticSampler (dw0 == 4, untouched), and duplicate Table offset dedup.
    let t1_records = [
        [0, 0, 1, 0, (0 << 8) | 8],   // Constants: raw s8 -> s16
        [1, 0, 2, 0, (1 << 8) | 9],   // Descriptor: raw s9 -> s17..=s18
        [3, 0, 2, 0, (2 << 8) | 11],  // Table: raw s11 -> s19..=s20
        [3, 16, 2, 0, (2 << 8) | 11], // Table dup offset: deduplicates at shifted s19..=s20
        [4, 0, 0, 0, 3 << 8],         // StaticSampler: untouched
        [5, 0, 2, 0, (3 << 8) | 13],  // ResourceHeap: raw s13 -> s21..=s22
        [6, 0, 2, 0, (4 << 8) | 15],  // SamplerHeap: raw s15 -> s23..=s24
    ];
    let dxbc = build_synthetic_nobc_table1_dxbc(13, &isa, Some(&psv0), &t1_records);
    let container = crate::dxbc::parse_dxbc_container(&dxbc).expect("parse mesh t1 dxbc");
    let dxil = container.dxil_bytes.expect("dxil chunk");

    let unpacked = unpack_nobc_fssm(dxil).expect("unpack mesh t1");
    assert_eq!(
        unpacked.table1,
        vec![
            FssmTable1Entry::Constants {
                root_dword_offset: 0,
                dword_count: 1,
                param_index: 0,
                sgpr_start: 16,
            },
            FssmTable1Entry::Descriptor {
                root_dword_offset: 0,
                dword_count: 2,
                param_index: 1,
                sgpr_start: 17,
            },
            FssmTable1Entry::Table {
                table_byte_offset: 0,
                dword_count: 2,
                param_index: 2,
                sgpr_start: 19,
            },
            FssmTable1Entry::StaticSampler { sampler_index: 3 },
            FssmTable1Entry::ResourceHeap {
                dword_count: 2,
                hint_param: 3,
                sgpr_start: 21,
            },
            FssmTable1Entry::SamplerHeap {
                dword_count: 2,
                hint_param: 4,
                sgpr_start: 23,
            },
        ]
    );

    let compiled = compile_nobc_fssm_to_spirv_with_meta(&container, dxil, ShaderStage::Mesh, None)
        .expect("mesh shader reading biased s16 should compile to MeshEXT");
    assert_eq!(compiled.words[0], crate::SPIRV_MAGIC);
    assert!(
        spirv_has_exec_model(&compiled.words, 5365),
        "expected OpEntryPoint MeshEXT (5365)"
    );
}

#[test]
fn nobc_fssm_mesh_table1_bias_fail_closed_and_non_mesh_unshifted() {
    let isa = minimal_mesh_triangle_isa();
    let psv0 = make_synthetic_psv0_mesh(0, 3, 1, [32, 1, 1]);

    // 1. Fail closed when raw sgpr_start < 8 for Mesh (e.g. s3 and s7).
    for raw_sgpr in [3u32, 7u32] {
        let t1_records = [[0, 0, 1, 0, raw_sgpr]];
        let dxbc = build_synthetic_nobc_table1_dxbc(13, &isa, Some(&psv0), &t1_records);
        let container = crate::dxbc::parse_dxbc_container(&dxbc).expect("parse");
        assert!(
            matches!(
                unpack_nobc_fssm(container.dxil_bytes.unwrap()),
                Err(ShaderBridgeError::Malformed(
                    "FSSM Table 1 mesh SGPR overlaps system SGPRs"
                ))
            ),
            "expected Malformed for mesh Table 1 raw s{raw_sgpr}"
        );
    }

    // 2. Fail closed when shifted span exceeds FIRST_SPECIAL_SGPR (106):
    //    raw s97 + 8 = s105, dword_count 2 -> end 107 > 106.
    //    And raw s98 + 8 = s106, dword_count 1 -> end 107 > 106.
    for (raw_sgpr, dword_count) in [(97u32, 2u32), (98u32, 1u32)] {
        let t1_records = [[0, 0, dword_count, 0, raw_sgpr]];
        let dxbc = build_synthetic_nobc_table1_dxbc(13, &isa, Some(&psv0), &t1_records);
        let container = crate::dxbc::parse_dxbc_container(&dxbc).expect("parse");
        assert!(
            matches!(
                unpack_nobc_fssm(container.dxil_bytes.unwrap()),
                Err(ShaderBridgeError::Malformed(
                    "FSSM Table 1 SGPR range out of bounds"
                ))
            ),
            "expected Malformed for mesh Table 1 raw s{raw_sgpr} count {dword_count}"
        );
    }

    // 3. Fail closed without wrapping or panicking when raw_sgpr_start + 8 overflows u8 (e.g. 248, 252).
    for raw_sgpr in [248u32, 252u32] {
        let t1_records = [[0, 0, 1, 0, raw_sgpr]];
        let dxbc = build_synthetic_nobc_table1_dxbc(13, &isa, Some(&psv0), &t1_records);
        let container = crate::dxbc::parse_dxbc_container(&dxbc).expect("parse");
        assert!(
            matches!(
                unpack_nobc_fssm(container.dxil_bytes.unwrap()),
                Err(ShaderBridgeError::Malformed(
                    "FSSM Table 1 SGPR range out of bounds"
                ))
            ),
            "expected Malformed for overflowing mesh Table 1 raw s{raw_sgpr}"
        );
    }

    // 4. Exact upper boundary: raw s96 + 8 = s104, dword_count 2 -> end 106 <= 106 succeeds.
    {
        let t1_records = [[3, 0, 2, 0, 96]];
        let dxbc = build_synthetic_nobc_table1_dxbc(13, &isa, Some(&psv0), &t1_records);
        let container = crate::dxbc::parse_dxbc_container(&dxbc).expect("parse");
        let unpacked = unpack_nobc_fssm(container.dxil_bytes.unwrap()).expect("boundary s96");
        assert_eq!(
            unpacked.table1,
            vec![FssmTable1Entry::Table {
                table_byte_offset: 0,
                dword_count: 2,
                param_index: 0,
                sgpr_start: 104,
            }]
        );
    }

    // 5. Regression: Vertex (1), Fragment (0), Compute (5), and None (2) preserve unshifted sgpr_start.
    for (kind, expected_stage) in [
        (1u32, Some(ShaderStage::Vertex)),
        (0u32, Some(ShaderStage::Fragment)),
        (5u32, Some(ShaderStage::Compute)),
        (2u32, None),
    ] {
        let t1_records = [
            [0, 0, 1, 0, (0 << 8) | 3],
            [1, 0, 2, 0, (1 << 8) | 8],
            [3, 0, 2, 0, (2 << 8) | 10],
            [5, 0, 2, 0, (3 << 8) | 12],
            [6, 0, 2, 0, (4 << 8) | 14],
        ];
        let dxbc = build_synthetic_nobc_table1_dxbc(kind, &[S_ENDPGM], None, &t1_records);
        let container = crate::dxbc::parse_dxbc_container(&dxbc).expect("parse");
        let unpacked = unpack_nobc_fssm(container.dxil_bytes.unwrap()).expect("unpack");
        assert_eq!(unpacked.stage, expected_stage);
        assert_eq!(
            unpacked.table1,
            vec![
                FssmTable1Entry::Constants {
                    root_dword_offset: 0,
                    dword_count: 1,
                    param_index: 0,
                    sgpr_start: 3,
                },
                FssmTable1Entry::Descriptor {
                    root_dword_offset: 0,
                    dword_count: 2,
                    param_index: 1,
                    sgpr_start: 8,
                },
                FssmTable1Entry::Table {
                    table_byte_offset: 0,
                    dword_count: 2,
                    param_index: 2,
                    sgpr_start: 10,
                },
                FssmTable1Entry::ResourceHeap {
                    dword_count: 2,
                    hint_param: 3,
                    sgpr_start: 12,
                },
                FssmTable1Entry::SamplerHeap {
                    dword_count: 2,
                    hint_param: 4,
                    sgpr_start: 14,
                },
            ],
            "expected unshifted Table 1 SGPRs for stage {expected_stage:?}"
        );
    }
}

#[test]
fn in_place_elision_vs_swappc_matches_patched_rebuild_byte_for_byte() {
    let s_swappc = |dst: u32, src: u32| -> u32 { 0xBE80_2100 | (dst << 16) | src };
    let v_mov_imm = |dst: u32, imm: u32| -> u32 { 0x7E00_0200 | (dst << 17) | (128 + imm) };
    let enc_exp = |target: u32, en: u32, done: bool, v: [u32; 4]| -> [u32; 2] {
        [
            0xF800_0000 | (u32::from(done) << 11) | (target << 4) | en,
            v[0] | (v[1] << 8) | (v[2] << 16) | (v[3] << 24),
        ]
    };
    let mut words = vec![s_swappc(4, 4), v_mov_imm(4, 0)];
    words.extend_from_slice(&enc_exp(12, 0xF, true, [4, 4, 4, 4]));
    words.push(S_ENDPGM);
    let isa: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let decoded = gfx10::decode(&isa).expect("decode");
    let mut in_place = ir::build(&isa, false, 256).expect("ir build");
    let (elided_swappcs, skip) =
        collect_elidable_vs_prolog_swappcs(&in_place, &decoded, isa.len(), ShaderStage::Vertex);
    assert_eq!(elided_swappcs, vec![0]);
    assert_eq!(skip, None);

    let mut patched_isa = isa.clone();
    patched_isa[0..4].copy_from_slice(&S_NOP_0.to_le_bytes());
    let reference = ir::build(&patched_isa, false, 256).expect("ir rebuild reference");

    assert!(elide_prolog_insts_in_place(
        &mut in_place,
        &[],
        &elided_swappcs
    ));
    assert!(
        !in_place
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| i.name() == "s_swappc_b64"),
        "no eligible s_swappc_b64 may survive in-place elision"
    );
    assert!(
        !in_place
            .inputs
            .iter()
            .any(|&(r, _)| r == Reg::S(4) || r == Reg::S(5)),
        "dead s_swappc_b64 source SGPR pair must be pruned from inputs"
    );

    let io = Io::default();
    let root = RootBlock::layout(&[], false).expect("empty root layout");
    let widths = ParamWidths::default();
    let spv_in_place = emit_vertex_root_with_options(
        &in_place,
        &io,
        &root,
        &[],
        VertexOptions { flip_y: true },
        &widths,
        EmitOptions::default(),
    )
    .expect("emit in-place vs");
    let spv_ref = emit_vertex_root_with_options(
        &reference,
        &io,
        &root,
        &[],
        VertexOptions { flip_y: true },
        &widths,
        EmitOptions::default(),
    )
    .expect("emit reference vs");
    assert_eq!(
        spv_in_place.words, spv_ref.words,
        "in-place VS s_swappc_b64 elision must emit byte-identical SPIR-V to patched rebuild"
    );
}

#[test]
fn in_place_elision_ps_prim_mask_m0_matches_patched_rebuild_byte_for_byte() {
    let s_mov = |dst: u32, src: u32| -> u32 { 0xBE80_0300 | (dst << 16) | src };
    let enc_p1_f32 = |dst: u32, i_reg: u32, row: u32, chan: u32| -> u32 {
        0xC800_0000 | (dst << 18) | (row << 10) | (chan << 8) | i_reg
    };
    let enc_p2_f32 = |dst: u32, j_reg: u32, row: u32, chan: u32| -> u32 {
        0xC801_0000 | (dst << 18) | (row << 10) | (chan << 8) | j_reg
    };
    let enc_exp = |target: u32, en: u32, done: bool, v: [u32; 4]| -> [u32; 2] {
        [
            0xF800_0000 | (u32::from(done) << 11) | (target << 4) | en,
            v[0] | (v[1] << 8) | (v[2] << 16) | (v[3] << 24),
        ]
    };
    let mut words = vec![
        s_mov(M0_SGPR as u32, 0),
        enc_p1_f32(4, 0, 0, 0),
        enc_p2_f32(4, 1, 0, 0),
    ];
    words.extend_from_slice(&enc_exp(0, 0xF, true, [4, 4, 4, 4]));
    words.push(S_ENDPGM);
    let isa: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let decoded = gfx10::decode(&isa).expect("decode");
    let mut in_place = ir::build(&isa, false, 256).expect("ir build");
    let none_covered = [false; FIRST_SPECIAL_SGPR as usize];
    let reads = collect_real_source_reads_inner(
        &in_place,
        &decoded,
        isa.len(),
        ShaderStage::Fragment,
        &[],
        &none_covered,
    );
    assert_eq!(reads.prim_mask_m0_inits, vec![0]);

    let mut patched_isa = isa.clone();
    patched_isa[0..4].copy_from_slice(&S_NOP_0.to_le_bytes());
    let reference = ir::build(&patched_isa, false, 256).expect("ir rebuild reference");

    assert!(elide_prolog_insts_in_place(
        &mut in_place,
        &reads.prim_mask_m0_inits,
        &[],
    ));
    assert!(
        !in_place
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| i.name() == "s_mov_b32" && i.machine.offset == 0),
        "no eligible prim_mask s_mov_b32 m0 may survive in-place elision"
    );
    assert!(
        !in_place.inputs.iter().any(|&(r, _)| r == Reg::S(0)),
        "dead prim_mask source SGPR must be pruned from inputs"
    );

    let io_from_prog = |prog: &ir::Program| -> Io {
        let mut inputs = Vec::new();
        for &(reg, val) in &prog.inputs {
            match reg {
                Reg::V(0) => inputs.push((
                    val,
                    Input::Barycentric {
                        kind: Barycentric::PerspectiveCenter,
                        index: 0,
                    },
                )),
                Reg::V(1) => inputs.push((
                    val,
                    Input::Barycentric {
                        kind: Barycentric::PerspectiveCenter,
                        index: 1,
                    },
                )),
                _ => {}
            }
        }
        Io {
            inputs,
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        }
    };
    let root = RootBlock::layout(&[], false).expect("empty root layout");
    let widths = ParamWidths::default().with_raw_barycentrics(true);
    let spv_in_place = emit_fragment_root_with_options(
        &in_place,
        &io_from_prog(&in_place),
        &root,
        &[],
        &widths,
        EmitOptions::default(),
    )
    .expect("emit in-place ps");
    let spv_ref = emit_fragment_root_with_options(
        &reference,
        &io_from_prog(&reference),
        &root,
        &[],
        &widths,
        EmitOptions::default(),
    )
    .expect("emit reference ps");
    assert_eq!(
        spv_in_place.words, spv_ref.words,
        "in-place PS prim_mask_m0 elision must emit byte-identical SPIR-V to patched rebuild"
    );
}

#[test]
fn in_place_elision_falls_back_when_invariant_violated() {
    let s_swappc = |dst: u32, src: u32| -> u32 { 0xBE80_2100 | (dst << 16) | src };
    let v_mov_sgpr = |vdst: u32, ssrc: u32| -> u32 { 0x7E00_0200 | (vdst << 17) | ssrc };
    let s_mov = |dst: u32, src: u32| -> u32 { 0xBE80_0300 | (dst << 16) | src };
    let to_bytes =
        |words: &[u32]| -> Vec<u8> { words.iter().flat_map(|w| w.to_le_bytes()).collect() };

    // (a) Written s_swappc_b64 dst value still has a consumer.
    let isa_live = to_bytes(&[s_swappc(4, 4), v_mov_sgpr(0, 4), S_ENDPGM]);
    let mut prog_live = ir::build(&isa_live, false, 256).expect("ir live");
    let orig_live = prog_live.clone();
    assert!(!elide_prolog_insts_in_place(&mut prog_live, &[], &[0]));
    assert_eq!(prog_live, orig_live);

    // (b) Offset missing from IR (or mismatched opcode/size).
    let isa_plain = to_bytes(&[S_ENDPGM]);
    let mut prog_plain = ir::build(&isa_plain, false, 256).expect("ir plain");
    let orig_plain = prog_plain.clone();
    assert!(!elide_prolog_insts_in_place(&mut prog_plain, &[0], &[]));
    assert_eq!(prog_plain, orig_plain);

    // (c) Reg::S(M0_SGPR) already present in program.inputs while elided m0 is live.
    let enc_p1_f32 = |dst: u32, i_reg: u32, row: u32, chan: u32| -> u32 {
        0xC800_0000 | (dst << 18) | (row << 10) | (chan << 8) | i_reg
    };
    let isa_m0 = to_bytes(&[s_mov(M0_SGPR as u32, 0), enc_p1_f32(4, 0, 0, 0), S_ENDPGM]);
    let mut prog_m0 = ir::build(&isa_m0, false, 256).expect("ir m0");
    prog_m0.inputs.push((Reg::S(M0_SGPR), Value(9999)));
    let orig_m0 = prog_m0.clone();
    assert!(!elide_prolog_insts_in_place(&mut prog_m0, &[0], &[]));
    assert_eq!(prog_m0, orig_m0);
}

#[test]
fn preselect_predicates_match_pure_gfx10_spv_gates_and_preserve_telemetry() {
    let to_bytes =
        |words: &[u32]| -> Vec<u8> { words.iter().flat_map(|w| w.to_le_bytes()).collect() };
    let v_mov_imm = |dst: u32, imm: u32| -> u32 { 0x7E00_0200 | (dst << 17) | (128 + imm) };
    // VOP1 `v_movrels_b32 v4, v5` (op = 0x43).
    let v_movrels = 0x7E08_8705u32;
    let prog_movrels = ir::build(&to_bytes(&[v_movrels, S_ENDPGM]), false, 256).expect("movrels");
    assert_eq!(prog_movrels.blocks[0].insts[0].name(), "v_movrels_b32");
    assert!(program_needs_helper_lane_approx(
        &prog_movrels,
        ShaderStage::Fragment
    ));
    assert!(!program_needs_helper_lane_approx(
        &prog_movrels,
        ShaderStage::Compute
    ));
    assert!(!program_needs_helper_lane_approx(
        &prog_movrels,
        ShaderStage::Vertex
    ));
    assert!(!program_needs_bvh_stub(&prog_movrels));

    let prog_strict =
        ir::build(&to_bytes(&[v_mov_imm(4, 0), S_ENDPGM]), false, 256).expect("strict");
    assert!(!program_needs_helper_lane_approx(
        &prog_strict,
        ShaderStage::Fragment
    ));
    assert!(!program_needs_bvh_stub(&prog_strict));

    // VOP1 `v_swap_b32 v4, v5` (op = 0x65).
    let v_swap_b32 = 0x7E08_CB05u32;
    let prog_swap = ir::build(&to_bytes(&[v_swap_b32, S_ENDPGM]), false, 256).expect("swap");
    assert_eq!(prog_swap.blocks[0].insts[0].name(), "v_swap_b32");
    assert!(program_needs_helper_lane_approx(
        &prog_swap,
        ShaderStage::Fragment
    ));
    assert!(!program_needs_helper_lane_approx(
        &prog_swap,
        ShaderStage::Compute
    ));

    // MIMG `image_bvh_intersect_ray v[12:15], v[1:11], s[8:11] dmask:0xf unorm r128`.
    let bvh_words = [0xF198_9F01u32, 0x0002_0C01u32, S_ENDPGM];
    let prog_bvh = ir::build(&to_bytes(&bvh_words), false, 256).expect("bvh");
    assert_eq!(
        prog_bvh.blocks[0].insts[0].name(),
        "image_bvh_intersect_ray"
    );
    assert!(program_needs_bvh_stub(&prog_bvh));
    assert!(!program_needs_helper_lane_approx(
        &prog_bvh,
        ShaderStage::Compute
    ));

    // Strict-only vertex shader increments `strict_ok` only.
    let enc_exp = |target: u32, en: u32, done: bool, v: [u32; 4]| -> [u32; 2] {
        [
            0xF800_0000 | (u32::from(done) << 11) | (target << 4) | en,
            v[0] | (v[1] << 8) | (v[2] << 16) | (v[3] << 24),
        ]
    };
    let mut vs_words = vec![v_mov_imm(4, 0)];
    vs_words.extend_from_slice(&enc_exp(12, 0xF, true, [4, 4, 4, 4]));
    vs_words.push(S_ENDPGM);
    let vs_dxbc = build_synthetic_nobc_table1_dxbc(1, &vs_words, None, &[]);
    let container = crate::dxbc::parse_dxbc_container(&vs_dxbc).expect("parse vs");
    let before = fssm_emit_counters();
    let _ = compile_nobc_fssm_to_spirv_with_options_meta(
        &container,
        container.dxil_bytes.unwrap(),
        ShaderStage::Vertex,
        None,
        ShaderCompileOptions::default(),
    )
    .expect("compile strict vs");
    let after = fssm_emit_counters();
    assert!(after.strict_ok > before.strict_ok);
    assert_eq!(after.approx_fallback_ok, before.approx_fallback_ok);
    assert_eq!(after.bvh_software_ok, before.bvh_software_ok);
    assert_eq!(
        after.approx_and_bvh_software_ok,
        before.approx_and_bvh_software_ok
    );
    assert_eq!(after.bvh_stub_fallback_ok, before.bvh_stub_fallback_ok);
    assert_eq!(after.approx_and_bvh_stub_ok, before.approx_and_bvh_stub_ok);

    // Verify env parsers and host-feature gating for BVH stub/float mode.
    assert!(!parse_force_bvh_stub(None));
    assert!(!parse_force_bvh_stub(Some("")));
    assert!(!parse_force_bvh_stub(Some("0")));
    assert!(!parse_force_bvh_stub(Some("false")));
    assert!(parse_force_bvh_stub(Some("1")));
    assert!(parse_force_bvh_stub(Some(" TRUE ")));
    assert!(parse_force_bvh_stub(Some("yes")));
    assert!(parse_force_bvh_stub(Some("on")));

    assert_eq!(parse_bvh_float_mode(None), BvhFloatMode::CheckedPortable);
    assert_eq!(
        parse_bvh_float_mode(Some("checked")),
        BvhFloatMode::CheckedPortable
    );
    assert_eq!(
        parse_bvh_float_mode(Some("native")),
        BvhFloatMode::NativeFloatPreserve
    );
    assert_eq!(
        parse_bvh_float_mode(Some(" NATIVE ")),
        BvhFloatMode::NativeFloatPreserve
    );
    assert_eq!(
        resolve_bvh_float_mode(BvhFloatMode::NativeFloatPreserve, false),
        BvhFloatMode::CheckedPortable
    );
    assert_eq!(
        resolve_bvh_float_mode(BvhFloatMode::NativeFloatPreserve, true),
        BvhFloatMode::NativeFloatPreserve
    );
    assert_eq!(
        resolve_bvh_float_mode(BvhFloatMode::CheckedPortable, true),
        BvhFloatMode::CheckedPortable
    );

    // Verify FssmEmitMode::from_options is exhaustive across Software vs StubMiss.
    let opts_refuse = EmitOptions::default();
    assert_eq!(
        FssmEmitMode::from_options(&opts_refuse),
        FssmEmitMode::Strict
    );
    let opts_sw =
        EmitOptions::default().with_bvh_mode(BvhMode::Software(BvhSpec::rdna2_public_spec()));
    assert_eq!(
        FssmEmitMode::from_options(&opts_sw),
        FssmEmitMode::BvhSoftware
    );
    let opts_approx_sw = opts_sw
        .clone()
        .with_helper_lane_policy(HelperLanePolicy::Approximate);
    assert_eq!(
        FssmEmitMode::from_options(&opts_approx_sw),
        FssmEmitMode::ApproxAndBvhSoftware
    );
    let opts_stub = EmitOptions::default().with_bvh_mode(BvhMode::StubMiss);
    assert_eq!(
        FssmEmitMode::from_options(&opts_stub),
        FssmEmitMode::BvhStub
    );
    let opts_approx_stub = opts_stub.with_helper_lane_policy(HelperLanePolicy::Approximate);
    assert_eq!(
        FssmEmitMode::from_options(&opts_approx_stub),
        FssmEmitMode::ApproxAndBvhStub
    );
}

#[test]
fn extract_fssm_ext_diag_hdr_100_160_clamps_to_code_off_and_0x160() {
    let make_raw = |code_off: usize, total_len: usize| -> Vec<u8> {
        let mut raw = vec![0u8; total_len];
        for off in (0x100..total_len.min(0x180)).step_by(4) {
            let val = 0x5000_0000u32 + ((off - 0x100) / 4) as u32;
            raw[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
        if code_off + 4 <= total_len {
            raw[code_off..code_off + 4].copy_from_slice(&0xDEAD_C0DEu32.to_le_bytes());
        }
        raw
    };

    // Minimal 0xF0 and 0x100 headers yield an empty window and never read ISA.
    for code_off in [0xF0usize, 0x100usize] {
        let raw = make_raw(code_off, 0x140);
        let hdr = FssmDiagHeader::from_raw(&raw, 2, code_off, code_off + 4);
        let ext = extract_fssm_ext_diag(hdr, &raw);
        assert!(ext.hdr_100_160.is_empty(), "code_off=0x{code_off:x}");
        assert!(!ext.hdr_100_160.contains("0xdeadc0de"));
    }

    // code_off == 0x140 clamps strictly before 0x140 (16 dwords, no sentinel).
    let raw_140 = make_raw(0x140, 0x180);
    let hdr_140 = FssmDiagHeader::from_raw(&raw_140, 3, 0x140, 0x144);
    let ext_140 = extract_fssm_ext_diag(hdr_140, &raw_140);
    let words_140: Vec<&str> = ext_140.hdr_100_160.split(',').collect();
    assert_eq!(words_140.len(), 16);
    assert_eq!(words_140[0], "0x50000000");
    assert_eq!(words_140[15], "0x5000000f");
    assert!(!ext_140.hdr_100_160.contains("0xdeadc0de"));

    // code_off == 0x180 caps at 0x160 (24 dwords).
    let raw_180 = make_raw(0x180, 0x1A0);
    let hdr_180 = FssmDiagHeader::from_raw(&raw_180, 4, 0x180, 0x184);
    let ext_180 = extract_fssm_ext_diag(hdr_180, &raw_180);
    let words_180: Vec<&str> = ext_180.hdr_100_160.split(',').collect();
    assert_eq!(words_180.len(), 24);
    assert_eq!(words_180[0], "0x50000000");
    assert_eq!(words_180[23], "0x50000017");

    // raw.len() == 0x120 clamps to raw.len() even if code_off > 0x160.
    let raw_short = make_raw(0x180, 0x120);
    let hdr_short = FssmDiagHeader::from_raw(&raw_short, 4, 0x180, 0x184);
    let ext_short = extract_fssm_ext_diag(hdr_short, &raw_short);
    let words_short: Vec<&str> = ext_short.hdr_100_160.split(',').collect();
    assert_eq!(words_short.len(), 8);
    assert_eq!(words_short[7], "0x50000007");
}

#[test]
fn collect_unmapped_vgpr_insts_tracks_direct_phi_and_movrel() {
    let to_bytes =
        |words: &[u32]| -> Vec<u8> { words.iter().flat_map(|w| w.to_le_bytes()).collect() };
    let vop1 =
        |op: u32, dst: u32, src0: u32| -> u32 { 0x7E00_0000 | (dst << 17) | (op << 9) | src0 };
    let vop2 = |op: u32, dst: u32, vsrc1: u32, src0: u32| -> u32 {
        (op << 25) | (dst << 17) | (vsrc1 << 9) | src0
    };
    let enc_exp = |target: u32, en: u32, done: bool, v: [u32; 4]| -> [u32; 2] {
        [
            0xF800_0000 | (u32::from(done) << 11) | (target << 4) | en,
            v[0] | (v[1] << 8) | (v[2] << 16) | (v[3] << 24),
        ]
    };

    // Direct read of unmapped v5, mapped v0 untouched, overwrite-only v6 ignored,
    // and exp reading unmapped v7.
    let mut isa = vec![
        vop1(1, 6, 128),        // v_mov_b32 v6, 0 (dst old value is NOT a source read)
        vop2(0x03, 10, 5, 256), // v_add_f32 v10, v0, v5
    ];
    isa.extend_from_slice(&enc_exp(0, 0x1, true, [7, 0, 0, 0]));
    isa.push(S_ENDPGM);
    let prog = ir::build(&to_bytes(&isa), false, 256).expect("build direct");
    let insts = collect_unmapped_vgpr_insts(&prog, &[5, 6, 7]);
    assert!(insts.contains(&"v_add_f32(v5)".to_string()), "{insts:?}");
    assert!(insts.contains(&"exp(v7)".to_string()), "{insts:?}");
    assert!(
        !insts.iter().any(|s| s.contains("v6")),
        "inactive-lane dst write should not appear: {insts:?}"
    );
    assert!(
        !insts.iter().any(|s| s.contains("v0")),
        "mapped v0 should not appear: {insts:?}"
    );

    // Phi-propagated read of unmapped v4 across a branch.
    let phi_isa = [
        0xBF84_0002u32,            // s_branch +2 (actually conditional via s_cbranch_scc0)
        vop1(1, 4, 129),           // v_mov_b32 v4, 1
        vop2(0x03, 8, 4, 256 + 4), // v_add_f32 v8, v4, v4
        S_ENDPGM,
    ];
    let mut cbranch_isa = phi_isa;
    cbranch_isa[0] = 0xBF84_0001u32; // s_cbranch_scc0 +1 -> skips v_mov_b32 v4, 1
    let phi_prog = ir::build(&to_bytes(&cbranch_isa), false, 256).expect("build phi");
    let phi_insts = collect_unmapped_vgpr_insts(&phi_prog, &[4]);
    assert_eq!(phi_insts, vec!["v_add_f32(v4)".to_string()]);

    // Indirect v_movrels_b32 reading unmapped v5 window element.
    let movrel_isa = [
        0x7E00_8705u32, // v_movrels_b32 v0, v5
        S_ENDPGM,
    ];
    let movrel_prog = ir::build(&to_bytes(&movrel_isa), false, 256).expect("build movrel");
    let movrel_insts = collect_unmapped_vgpr_insts(&movrel_prog, &[5]);
    assert!(
        movrel_insts
            .iter()
            .any(|s| s.starts_with("v_movrels_b32(") && s.contains("v5")),
        "expected v_movrels_b32 referencing v5, got {movrel_insts:?}"
    );
}

#[test]
fn format_fssm_vgpr_diag_with_details_formats_mapped_unmapped_insts_and_bary() {
    let mut raw = vec![0u8; 0x120];
    raw[0x100..0x104].copy_from_slice(&0x1122_3344u32.to_le_bytes());
    raw[0x110..0x114].copy_from_slice(&0xDEAD_C0DEu32.to_le_bytes());
    let hdr = FssmDiagHeader::from_raw(&raw, 5, 0x110, 0x118);
    let read: BTreeSet<u8> = [0, 1, 2, 5].into_iter().collect();
    let inputs = vec![DxbcSignatureElement {
        semantic_name: "TEXCOORD".to_string(),
        semantic_index: 0,
        system_value_type: 0,
        component_type: 3,
        register: 0,
        mask: 0x3,
        read_write_mask: 0x3,
    }];
    let mut mapped = HashMap::new();
    mapped.insert(
        0,
        Input::Barycentric {
            kind: Barycentric::PerspectiveCenter,
            index: 0,
        },
    );
    mapped.insert(
        1,
        Input::Barycentric {
            kind: Barycentric::PerspectiveCenter,
            index: 1,
        },
    );
    let mapped_summary = format_mapped_vgprs_summary(&mapped);
    assert_eq!(mapped_summary, "v0:Bary(PC,0),v1:Bary(PC,1)");
    let insts = vec!["v_add_f32(v5)".to_string()];

    // Vertex omits bary_i / bary_j.
    let vs_line = format_fssm_vgpr_diag_with_details(
        ShaderStage::Vertex,
        "vertex_vgpr_unmapped",
        &read,
        &inputs,
        hdr,
        &raw,
        &[2, 5],
        "v0:VertexId",
        &insts,
        None,
    );
    assert!(vs_line.contains("hdr_100_160=[0x11223344,0x00000000,0x00000000,0x00000000]"));
    assert!(!vs_line.contains("0xdeadc0de"));
    assert!(vs_line.contains("unmapped=[v2,v5] mapped=[v0:VertexId] vgpr_insts=[v_add_f32(v5)]"));
    assert!(!vs_line.contains("bary_i=") && !vs_line.contains("bary_j="));

    // Fragment includes bary_i / bary_j.
    let bi: BTreeSet<u8> = [0].into_iter().collect();
    let bj: BTreeSet<u8> = [1].into_iter().collect();
    let ps_line = format_fssm_vgpr_diag_with_details(
        ShaderStage::Fragment,
        "fragment_vgpr_unmapped",
        &read,
        &inputs,
        hdr,
        &raw,
        &[2, 5],
        &mapped_summary,
        &insts,
        Some((&bi, &bj)),
    );
    assert!(ps_line.contains("bary_i=[v0] bary_j=[v1]"));
}

#[test]
fn extract_spv_err_op_window_center_and_boundary_edges() {
    // Verify typed offset extraction for all ShaderError variants.
    assert_eq!(
        spv_err_offset(&gfx10_spv::ShaderError::Isa {
            offset: 0x18,
            reason: "bad"
        }),
        Some(0x18)
    );
    assert_eq!(
        spv_err_offset(&gfx10_spv::ShaderError::Unsupported {
            offset: 0x24,
            what: "pc pointer read as data"
        }),
        Some(0x24)
    );
    assert_eq!(spv_err_offset(&gfx10_spv::ShaderError::NotDxbc), None);
    assert_eq!(
        spv_err_offset(&gfx10_spv::ShaderError::Malformed("x")),
        None
    );

    // 12 instructions where index 5 is an 8-byte `exp` instruction.
    let mut words = Vec::new();
    for i in 0..5u32 {
        words.push(S_NOP_0 + i);
    }
    let exp_off = words.len() * 4;
    words.extend_from_slice(&[0xF800_08C1u32, 0x0000_0000u32]); // exp pos0, done
    for i in 0..5u32 {
        words.push(S_NOP_0 + i);
    }
    words.push(S_ENDPGM);
    let isa: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let decoded = gfx10::decode(&isa).expect("decode 12 insts");
    assert_eq!(decoded.len(), 12);

    // Start boundary (center 0): [0..=4] -> 5 entries.
    let w0 = extract_spv_err_op_window_from_decoded(&decoded, decoded[0].offset, false).unwrap();
    assert_eq!(w0.err_op, "s_nop@0x0");
    assert_eq!(w0.err_win.split(',').count(), 5);
    assert!(w0.err_win.starts_with("s_nop@0x0,"));
    let w0_ops: Vec<&str> = w0.err_win_ops.split(';').collect();
    assert_eq!(w0_ops.len(), 5);
    assert!(w0_ops[0].starts_with("*s_nop(") && w0_ops[0].ends_with("@0x0"));
    assert_eq!(w0_ops.iter().filter(|s| s.starts_with('*')).count(), 1);

    // Middle + interior byte of 8-byte exp instruction (center 5): [0..=9] -> 10 entries.
    let w5 = extract_spv_err_op_window_from_decoded(&decoded, exp_off + 4, false).unwrap();
    assert_eq!(w5.err_op, format!("exp@0x{exp_off:x}"));
    assert_eq!(w5.center_inst.offset, exp_off);
    let w5_items: Vec<&str> = w5.err_win.split(',').collect();
    assert_eq!(w5_items.len(), 10);
    assert_eq!(w5_items[5], w5.err_op);
    let w5_ops: Vec<&str> = w5.err_win_ops.split(';').collect();
    assert_eq!(w5_ops.len(), 10);
    assert!(
        w5_ops[5].starts_with("*exp(") && w5_ops[5].ends_with(&format!("@0x{exp_off:x}")),
        "unexpected center entry: {}",
        w5_ops[5]
    );
    assert_eq!(w5_ops.iter().filter(|s| s.starts_with('*')).count(), 1);

    // End boundary (center 11): [3..=11] -> 9 entries.
    let last_off = decoded[11].offset;
    let w11 = extract_spv_err_op_window(&isa, Some(last_off), false).unwrap();
    assert_eq!(w11.err_op, format!("s_endpgm@0x{last_off:x}"));
    assert_eq!(w11.center_inst.offset, last_off);
    let w11_items: Vec<&str> = w11.err_win.split(',').collect();
    assert_eq!(w11_items.len(), 9);
    assert_eq!(*w11_items.last().unwrap(), w11.err_op);
    let w11_ops: Vec<&str> = w11.err_win_ops.split(';').collect();
    assert_eq!(w11_ops.len(), 9);
    assert!(
        w11_ops[8].starts_with("*s_endpgm(") && w11_ops[8].ends_with(&format!("@0x{last_off:x}")),
        "unexpected end center entry: {}",
        w11_ops[8]
    );
    assert_eq!(w11_ops.iter().filter(|s| s.starts_with('*')).count(), 1);

    // Out-of-bounds offset and None yield None.
    assert!(extract_spv_err_op_window(&isa, Some(isa.len() + 4), false).is_none());
    assert!(extract_spv_err_op_window(&isa, None, false).is_none());
}

#[test]
fn extract_spv_err_op_window_operands_redaction_cap_and_wave_width() {
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| {
        0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    };
    let words = [
        S_NOP_0,                 // 0
        S_NOP_0 + 1,             // 1
        S_NOP_0 + 2,             // 2 (window start for center 10)
        sop1(0x03, 0, 1),        // 3: s_mov_b32 s0, s1
        sop1(0x03, 126, 255),    // 4: s_mov_b32 exec_lo, lit(0x12345678)
        0x1234_5678u32,          //    literal payload — must never appear
        0x7D88_0084u32,          // 5: v_cmp_gt_u32 vcc/vcc_lo, 4, v0
        sop1(0x03, 124, 129),    // 6: s_mov_b32 m0, 1
        sop1(0x04, 106, 126),    // 7: s_mov_b64 vcc, exec
        sop2(0x15, 106, 126, 2), // 8: s_andn2_b64 vcc, exec, s[2:3]
        S_NOP_0 + 3,             // 9
        sop1(0x03, 2, 3),        // 10 (center): s_mov_b32 s2, s3
        S_NOP_0 + 4,             // 11
        S_NOP_0 + 5,             // 12
        S_NOP_0 + 6,             // 13
        S_NOP_0 + 7,             // 14 (window end for center 10)
        S_ENDPGM,                // 15 (outside window)
    ];
    let isa: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let decoded = gfx10::decode(&isa).expect("decode 16 insts");
    assert_eq!(decoded.len(), 16);

    let center_off = decoded[10].offset;
    let w32 = extract_spv_err_op_window_from_decoded(&decoded, center_off, false).unwrap();
    let w64 = extract_spv_err_op_window_from_decoded(&decoded, center_off, true).unwrap();

    // Asymmetric [-8..+4] window around index 10 -> [2..=14] = 13 entries, center at slot 8.
    let items32: Vec<&str> = w32.err_win_ops.split(';').collect();
    assert_eq!(w32.err_win.split(',').count(), 13);
    assert_eq!(items32.len(), 13);
    assert_eq!(
        items32[8],
        format!("*s_mov_b32(s2<-s3)@0x{center_off:x}"),
        "ops={}",
        w32.err_win_ops
    );
    assert_eq!(items32.iter().filter(|s| s.starts_with('*')).count(), 1);
    assert!(
        !w32.err_win_ops
            .contains(&format!("@0x{:x}", decoded[1].offset))
    );
    assert!(
        !w32.err_win_ops
            .contains(&format!("@0x{:x}", decoded[15].offset))
    );

    // Strict literal redaction: raw 32-bit payload must never appear anywhere.
    for ops in [&w32.err_win_ops, &w64.err_win_ops] {
        assert!(ops.contains("s_mov_b32(exec_lo<-lit)"), "ops={ops}");
        assert!(!ops.contains("12345678"), "literal leaked in {ops}");
        assert!(ops.len() <= MAX_FSSM_SPV_ERR_WIN_OPS_CHARS);
        assert!(
            !ops.contains(' ') && !ops.contains('/') && !ops.contains('\\') && !ops.contains('\n'),
            "privacy invariant violated in {ops}"
        );
    }
    let lit_inst = format_inst_operand_summary(&decoded[4], false);
    assert_eq!(lit_inst, "s_mov_b32(exec_lo<-lit)");
    assert!(!lit_inst.contains("12345678"));

    // Wave32 vs Wave64 operand widths on v_cmp_gt_u32 (index 5 -> window slot 3).
    let items64: Vec<&str> = w64.err_win_ops.split(';').collect();
    assert!(
        items32[3].contains("v_cmp_gt_u32(vcc_lo<-"),
        "w32={}",
        items32[3]
    );
    assert!(
        items64[3].contains("v_cmp_gt_u32(vcc<-"),
        "w64={}",
        items64[3]
    );

    // Deterministic total-length cap using truncate_diag_ascii.
    let capped = format_spv_err_win_ops_with_cap(&decoded[2..=14], 8, false, 64);
    assert!(capped.len() <= 64, "len={}: {capped}", capped.len());
    assert!(capped.ends_with("..."), "expected ellipsis: {capped}");
    assert!(!capped.contains("12345678"), "literal leaked in {capped}");
}

#[test]
fn is_cfg_structurizer_refusal_matches_structured_errors() {
    for what in [
        "selection merge does not nest",
        "selection merge is shared",
        "selection merge is a loop exit",
        "selection merge is a loop header",
        "selection merge is a loop merge",
        "selection merge is a ladder step",
        "selection in a loop header",
        "unstructured acyclic selection",
        "unstructured control flow",
        "unreachable block",
        "block that never reaches an end",
        "indirect branch",
        "two edges from one block",
        "loop exit dispatch does not nest",
        "loop exit successor is shared",
        "loop exit from one block to several successors",
        "loop exit not dominated by its header",
        "loop exit owned by a nested loop",
        "loop without one exit",
        "loop continue from nested loop",
        "irreducible control flow",
        "switch target mismatch",
    ] {
        assert!(
            is_cfg_structurizer_refusal(&gfx10_spv::ShaderError::Unsupported {
                offset: 0x10,
                what
            }),
            "expected CFG refusal match for {what:?}"
        );
    }

    for err in [
        gfx10_spv::ShaderError::Unsupported {
            offset: 0x0,
            what: "s_movrels_b32",
        },
        gfx10_spv::ShaderError::Unsupported {
            offset: 0x4,
            what: "pc pointer read as data",
        },
        gfx10_spv::ShaderError::Isa {
            offset: 0x8,
            reason: "selection merge does not nest",
        },
        gfx10_spv::ShaderError::NotDxbc,
        gfx10_spv::ShaderError::Malformed("selection merge"),
    ] {
        assert!(
            !is_cfg_structurizer_refusal(&err),
            "did not expect CFG refusal match for {err:?}"
        );
    }
}

#[test]
fn format_fssm_spv_err_cfg_summary_diamond_loop_and_caps() {
    let mk_block = |offset: usize, preds: Vec<usize>, exit: ir::Exit| ir::Block {
        offset,
        preds,
        phis: Vec::new(),
        insts: Vec::new(),
        exit,
    };

    // Synthetic diamond + multi-exit loop + duplicate-offset block copy:
    // b0@0x0 -> 1,2 (diamond header)
    // b1@0x10 -> 3 (then arm)
    // b2@0x20 -> 3 (else arm)
    // b3@0x30 -> 4,6 (loop header)
    // b4@0x40 -> 3,5 (loop body: backedge or exit)
    // b5@0x50 -> ind (second exit path)
    // b6@0x60 -> end
    // b7@0x30 -> 4,6 (copy sharing offset 0x30 — `*` must stay on first match b3)
    let program = ir::Program {
        wave64: false,
        vgprs: 0,
        code: Vec::new(),
        code_intervals: Vec::new(),
        blocks: vec![
            mk_block(
                0x0,
                vec![],
                ir::Exit::Branch {
                    taken: 1,
                    not_taken: 2,
                },
            ),
            mk_block(0x10, vec![0], ir::Exit::Jump(3)),
            mk_block(0x20, vec![0], ir::Exit::Jump(3)),
            mk_block(
                0x30,
                vec![1, 2, 4],
                ir::Exit::Branch {
                    taken: 4,
                    not_taken: 6,
                },
            ),
            mk_block(
                0x40,
                vec![3, 7],
                ir::Exit::Branch {
                    taken: 3,
                    not_taken: 5,
                },
            ),
            mk_block(0x50, vec![4], ir::Exit::Indirect),
            mk_block(0x60, vec![3, 7], ir::Exit::End),
            mk_block(
                0x30,
                vec![],
                ir::Exit::Branch {
                    taken: 4,
                    not_taken: 6,
                },
            ),
        ],
        inputs: Vec::new(),
    };

    let summary = format_fssm_spv_err_cfg_summary(&program, Some(0x30));
    assert_eq!(
        summary,
        "blocks=8 err_b=3 [b0@0x0p0->1,2; b1@0x10p1->3; b2@0x20p1->3; *b3@0x30p3->4,6; b4@0x40p2->3,5; b5@0x50p1->ind; b6@0x60p2->end; b7@0x30p0->4,6]"
    );
    assert!(!summary.contains('/') && !summary.contains('\\') && !summary.contains('\n'));

    // Missing/unmatched offset yields err_b=none and no `*` marker.
    let unmatched = format_fssm_spv_err_cfg_summary(&program, Some(0xDEAD));
    assert!(unmatched.starts_with("blocks=8 err_b=none ["));
    assert!(!unmatched.contains('*'));

    // Instruction-interior offset resolves to the owning block.
    let mut inst_prog = program.clone();
    let inst_bytes: Vec<u8> = [S_NOP_0, S_NOP_0, S_ENDPGM]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let decoded_insts = gfx10::decode(&inst_bytes).expect("decode");
    assert_eq!(decoded_insts[1].offset, 4);
    inst_prog.blocks[1].insts.push(ir::Inst {
        machine: decoded_insts[1].clone(),
        fields: decoded_insts[1].fields(false),
        reads: Vec::new(),
        writes: Vec::new(),
    });
    let interior = format_fssm_spv_err_cfg_summary(&inst_prog, Some(4));
    assert!(interior.contains("err_b=1 "));
    assert!(interior.contains("*b1@0x10p1->3"));

    // Large CFG hits deterministic 96-block and 1500-char caps.
    let mut big_blocks = Vec::new();
    for i in 0..140usize {
        let exit = if i + 1 < 140 {
            ir::Exit::Branch {
                taken: i + 1,
                not_taken: (i + 2).min(139),
            }
        } else {
            ir::Exit::End
        };
        let preds = if i == 0 { vec![] } else { vec![i - 1] };
        big_blocks.push(mk_block(i * 0x10, preds, exit));
    }
    let big_program = ir::Program {
        wave64: false,
        vgprs: 0,
        code: Vec::new(),
        code_intervals: Vec::new(),
        blocks: big_blocks,
        inputs: Vec::new(),
    };
    let big_summary = format_fssm_spv_err_cfg_summary(&big_program, Some(0x20));
    assert!(big_summary.len() <= 1500, "len={}", big_summary.len());
    assert!(big_summary.starts_with("blocks=140 err_b=2 ["));
    assert!(big_summary.contains("...(+"));
    assert!(big_summary.ends_with(']'));
    assert!(
        !big_summary.contains("b96@"),
        "must cap at 96 blocks: {big_summary}"
    );
    assert!(
        !big_summary.contains('/') && !big_summary.contains('\\') && !big_summary.contains('\n')
    );
    // Repeat call is strictly deterministic.
    assert_eq!(
        big_summary,
        format_fssm_spv_err_cfg_summary(&big_program, Some(0x20))
    );

    // Tight char cap truncates cleanly within bound.
    let tight = format_fssm_spv_err_cfg_summary_with_caps(&big_program, Some(0), 96, 80);
    assert!(tight.len() <= 80, "tight len={}: {tight}", tight.len());
    assert!(tight.contains("...(+"));
    assert!(tight.ends_with(']'));
}

#[test]
fn format_fssm_spv_err_cfg_summary_centers_window_around_late_err_block() {
    let mk_block = |offset: usize, preds: Vec<usize>, exit: ir::Exit| ir::Block {
        offset,
        preds,
        phis: Vec::new(),
        insts: Vec::new(),
        exit,
    };

    let total = 200usize;
    let mut blocks = Vec::with_capacity(total);
    for i in 0..total {
        let exit = if i + 1 < total {
            ir::Exit::Branch {
                taken: i + 1,
                not_taken: (i + 2).min(total - 1),
            }
        } else {
            ir::Exit::End
        };
        let preds = if i == 0 { vec![] } else { vec![i - 1] };
        blocks.push(mk_block(i * 0x10, preds, exit));
    }
    let program = ir::Program {
        wave64: false,
        vgprs: 0,
        code: Vec::new(),
        code_intervals: Vec::new(),
        blocks,
        inputs: Vec::new(),
    };

    // 200-block CFG with err_b=140 centers around *b140@ within 1500 chars.
    let centered = format_fssm_spv_err_cfg_summary(&program, Some(140 * 0x10));
    assert!(centered.len() <= 1500, "len={}", centered.len());
    assert!(
        centered.starts_with("blocks=200 err_b=140 [...(+"),
        "unexpected prefix: {centered}"
    );
    assert!(centered.ends_with(']'));
    assert!(centered.contains("*b140@0x8c0p1->141,142"), "{centered}");
    assert!(centered.contains("b139@0x8b0p1->140,141"), "{centered}");
    assert!(centered.contains("b141@0x8d0p1->142,143"), "{centered}");
    assert!(!centered.contains("b0@"), "{centered}");
    assert!(centered.contains("; ...(+"), "{centered}");
    assert!(
        !centered.contains('/') && !centered.contains('\\') && !centered.contains('\n'),
        "{centered}"
    );
    assert_eq!(
        centered,
        format_fssm_spv_err_cfg_summary(&program, Some(140 * 0x10))
    );

    // Tight max_chars where only *b140@ fits still preserves the failing block.
    let exact_single = "blocks=200 err_b=140 [...(+140); *b140@0x8c0p1->141,142; ...(+59)]";
    let tight_single = format_fssm_spv_err_cfg_summary_with_caps(
        &program,
        Some(140 * 0x10),
        96,
        exact_single.len(),
    );
    assert_eq!(tight_single, exact_single);
    assert!(tight_single.len() <= exact_single.len());

    // Ultra-tight max_chars that cannot fit a single entry falls back cleanly.
    let ultra_tight = format_fssm_spv_err_cfg_summary_with_caps(&program, Some(140 * 0x10), 96, 40);
    assert!(
        ultra_tight.len() <= 40,
        "len={}: {ultra_tight}",
        ultra_tight.len()
    );

    // err_b at the very end fills remaining budget with predecessors and omits tail ellipsis.
    let tail_err = format_fssm_spv_err_cfg_summary(&program, Some((total - 1) * 0x10));
    assert!(tail_err.len() <= 1500, "len={}", tail_err.len());
    assert!(
        tail_err.starts_with("blocks=200 err_b=199 [...(+"),
        "{tail_err}"
    );
    assert!(tail_err.contains("b198@0xc60p1->199,199"), "{tail_err}");
    assert!(tail_err.ends_with("*b199@0xc70p1->end]"), "{tail_err}");
    assert!(!tail_err.contains("; ...(+"), "{tail_err}");

    // Block-cap-only centering allocates ~2/3 before and ~1/3 after err_b.
    let block_capped =
        format_fssm_spv_err_cfg_summary_with_caps(&program, Some(140 * 0x10), 10, 1500);
    assert!(
        block_capped.starts_with("blocks=200 err_b=140 [...(+134); "),
        "{block_capped}"
    );
    assert!(block_capped.contains("b134@"), "{block_capped}");
    assert!(!block_capped.contains("b133@"), "{block_capped}");
    assert!(block_capped.contains("*b140@"), "{block_capped}");
    assert!(block_capped.contains("b143@"), "{block_capped}");
    assert!(!block_capped.contains("b144@"), "{block_capped}");
    assert!(block_capped.ends_with("; ...(+56)]"), "{block_capped}");

    // When the 0.. prefix already reaches err_b, start remains 0.
    let early = format_fssm_spv_err_cfg_summary_with_caps(&program, Some(5 * 0x10), 10, 1500);
    assert!(early.starts_with("blocks=200 err_b=5 [b0@"), "{early}");
    assert!(early.contains("*b5@"), "{early}");
    assert!(early.ends_with("; ...(+190)]"), "{early}");

    // When max_chars (not max_blocks) omits err_b from the 0.. prefix, window centers on err_b.
    let char_capped =
        format_fssm_spv_err_cfg_summary_with_caps(&program, Some(140 * 0x10), 200, 250);
    assert!(
        char_capped.len() <= 250,
        "len={}: {char_capped}",
        char_capped.len()
    );
    assert!(
        char_capped.starts_with("blocks=200 err_b=140 [...(+"),
        "{char_capped}"
    );
    assert!(char_capped.contains("*b140@"), "{char_capped}");
    assert!(!char_capped.contains("b0@"), "{char_capped}");
}

#[test]
fn format_fssm_spv_err_ir_summary_block_start_phis_prioritized_and_all_arm_kinds() {
    let decode_words = |words: &[u32]| {
        let bytes: Vec<u8> = words.iter().copied().flat_map(u32::to_le_bytes).collect();
        gfx10::decode(&bytes).expect("decode")
    };
    let s_mov_0 = 0xBE80_0300 | 0x80; // s_mov_b32 s0, 0
    let decoded = decode_words(&[s_mov_0, S_NOP_0, S_ENDPGM]);
    let def_inst = ir::Inst {
        machine: decoded[0].clone(),
        fields: decoded[0].fields(false),
        reads: Vec::new(),
        writes: vec![(Reg::S(0), Value(20))],
    };

    let mk_block = |offset: usize,
                    preds: Vec<usize>,
                    phis: Vec<ir::Phi>,
                    insts: Vec<ir::Inst>,
                    exit: ir::Exit| ir::Block {
        offset,
        preds,
        phis,
        insts,
        exit,
    };

    let program = ir::Program {
        wave64: false,
        vgprs: 4,
        code: Vec::new(),
        code_intervals: Vec::new(),
        blocks: vec![
            // b0@0x0 -> branch to 1, 2
            mk_block(
                0x0,
                vec![],
                Vec::new(),
                vec![def_inst],
                ir::Exit::Branch {
                    taken: 1,
                    not_taken: 2,
                },
            ),
            // b1@0x10 -> jump to 3; defines phi Value(10)
            mk_block(
                0x10,
                vec![0],
                vec![ir::Phi {
                    reg: Reg::S(2),
                    value: Value(10),
                    args: vec![Value(1)],
                }],
                Vec::new(),
                ir::Exit::Jump(3),
            ),
            // b2@0x20 -> indirect (exercises indirect exit kind)
            mk_block(0x20, vec![0], Vec::new(), Vec::new(), ir::Exit::Indirect),
            // b3@0x30: block start with mixed special + ordinary phis and all arm kinds:
            //   Value(1)  -> in(s1)
            //   Value(10) -> phi(b1@0x10)
            //   Value(20) -> op@0x0
            //   Value(99) -> undef
            // Ordinary phis (v0, s0) must sort before special phis (exec_lo, scc).
            mk_block(
                0x30,
                vec![1, 2, 0],
                vec![
                    ir::Phi {
                        reg: Reg::S(ir::EXEC),
                        value: Value(30),
                        args: vec![Value(1), Value(1), Value(1)],
                    },
                    ir::Phi {
                        reg: Reg::Scc,
                        value: Value(31),
                        args: vec![Value(20), Value(20), Value(20)],
                    },
                    ir::Phi {
                        reg: Reg::S(0),
                        value: Value(32),
                        args: vec![Value(1), Value(10), Value(20)],
                    },
                    ir::Phi {
                        reg: Reg::V(0),
                        value: Value(33),
                        args: vec![Value(99), Value(10), Value(1)],
                    },
                ],
                Vec::new(),
                ir::Exit::End,
            ),
        ],
        inputs: vec![(Reg::S(1), Value(1))],
    };

    let summary = format_fssm_spv_err_ir_summary(&program, 0x30, false);
    assert_eq!(
        summary,
        "b=3@0x30 start=true preds=[1:jump,2:indirect,0:branch] phis=[s0(in(s1),phi(b1@0x10),op@0x0);v0(undef,phi(b1@0x10),in(s1));exec_lo(in(s1),in(s1),in(s1));scc(op@0x0,op@0x0,op@0x0)]"
    );
    assert!(!summary.contains('/') && !summary.contains('\\') && !summary.contains('\n'));
}

#[test]
fn format_fssm_spv_err_ir_summary_defs_expand_phi_filter_specials_and_redact_literals() {
    let decode_words = |words: &[u32]| {
        let bytes: Vec<u8> = words.iter().copied().flat_map(u32::to_le_bytes).collect();
        gfx10::decode(&bytes).expect("decode")
    };
    // [0] @0x0: s_mov_b32 s0, 0x12345678 (2 dwords -> literal MUST redact as `lit`)
    // [1] @0x8: s_mov_b32 s4, s0 (1 dword -> interior offset inside b1)
    // [2] @0xc: s_endpgm
    let s_mov_lit = 0xBE80_0300 | 0xFF;
    let s_mov_s4_s0 = 0xBE80_0300 | (4 << 16);
    let decoded = decode_words(&[s_mov_lit, 0x1234_5678, s_mov_s4_s0, S_ENDPGM]);
    assert_eq!(decoded[0].offset, 0);
    assert_eq!(decoded[1].offset, 8);

    let lit_def_inst = ir::Inst {
        machine: decoded[0].clone(),
        fields: decoded[0].fields(false),
        reads: Vec::new(),
        writes: vec![(Reg::S(0), Value(20))],
    };
    let failing_inst = ir::Inst {
        machine: decoded[1].clone(),
        fields: decoded[1].fields(false),
        // Include duplicate s0, implicit specials (exec, scc, vcc, m0), input s1,
        // literal-defining s0, phi-defined v2 (with cycle back to itself!), and undef v3.
        reads: vec![
            (Reg::S(ir::EXEC), Value(50)),
            (Reg::Scc, Value(51)),
            (Reg::S(ir::VCC), Value(52)),
            (Reg::S(107), Value(53)),
            (Reg::S(ir::M0), Value(54)),
            (Reg::S(127), Value(55)),
            (Reg::S(1), Value(1)),
            (Reg::S(0), Value(20)),
            (Reg::S(0), Value(20)), // duplicate reg must be deduplicated
            (Reg::V(2), Value(40)),
            (Reg::V(3), Value(99)),
        ],
        writes: vec![(Reg::S(4), Value(60))],
    };

    let program = ir::Program {
        wave64: false,
        vgprs: 8,
        code: Vec::new(),
        code_intervals: Vec::new(),
        blocks: vec![
            ir::Block {
                offset: 0x0,
                preds: Vec::new(),
                phis: Vec::new(),
                insts: vec![lit_def_inst],
                exit: ir::Exit::Jump(1),
            },
            ir::Block {
                offset: 0x4,
                preds: vec![0, 1],
                // Self-referencing loop phi checks 1-level resolution is cycle-safe.
                phis: vec![ir::Phi {
                    reg: Reg::V(2),
                    value: Value(40),
                    args: vec![Value(1), Value(40), Value(20)],
                }],
                insts: vec![failing_inst],
                exit: ir::Exit::End,
            },
        ],
        inputs: vec![(Reg::S(1), Value(1))],
    };

    // Offset 9 is inside instruction at 0x8 (non-start offset of b1@0x4).
    let summary = format_fssm_spv_err_ir_summary(&program, 0x9, false);
    assert_eq!(
        summary,
        "b=1@0x4 start=false preds=[0:jump,1:end] defs=[s1=in(s1);s0=s_mov_b32(s0<-lit);v2=phi(b1@0x4:in(s1),phi(b1@0x4),op@0x0);v3=undef]"
    );
    assert!(
        !summary.contains("12345678"),
        "raw literal leaked: {summary}"
    );
    assert!(!summary.contains("exec"), "exec leaked: {summary}");
    assert!(!summary.contains("scc"), "scc leaked: {summary}");
    assert!(!summary.contains("vcc"), "vcc leaked: {summary}");
    assert!(!summary.contains("m0"), "m0 leaked: {summary}");
    assert!(
        !summary.contains("phis="),
        "non-start must omit phis: {summary}"
    );

    // Unmatched offset returns b=none@0x... without panicking.
    assert_eq!(
        format_fssm_spv_err_ir_summary(&program, 0xDEAD, false),
        "b=none@0xdead"
    );
}

#[test]
fn format_fssm_spv_err_ir_summary_enforces_deterministic_char_cap() {
    let mut phis = Vec::new();
    for i in 0..80u8 {
        phis.push(ir::Phi {
            reg: Reg::V(i),
            value: Value(100 + u32::from(i)),
            args: vec![Value(1), Value(2), Value(3), Value(4)],
        });
    }
    let program = ir::Program {
        wave64: false,
        vgprs: 80,
        code: Vec::new(),
        code_intervals: Vec::new(),
        blocks: vec![
            ir::Block {
                offset: 0x0,
                preds: Vec::new(),
                phis: Vec::new(),
                insts: Vec::new(),
                exit: ir::Exit::Jump(1),
            },
            ir::Block {
                offset: 0x10,
                preds: vec![0, 0, 0, 0],
                phis,
                insts: Vec::new(),
                exit: ir::Exit::End,
            },
        ],
        inputs: vec![
            (Reg::S(0), Value(1)),
            (Reg::S(1), Value(2)),
            (Reg::S(2), Value(3)),
            (Reg::S(3), Value(4)),
        ],
    };

    let full = format_fssm_spv_err_ir_summary(&program, 0x10, false);
    assert!(
        full.len() <= MAX_FSSM_SPV_ERR_IR_CHARS,
        "len={}",
        full.len()
    );
    assert!(
        full.ends_with("..."),
        "expected truncation ellipsis: {full}"
    );
    assert!(full.starts_with("b=1@0x10 start=true preds=[0:jump,0:jump,0:jump,0:jump] phis=[v0("));
    assert_eq!(full, format_fssm_spv_err_ir_summary(&program, 0x10, false));

    let tight = format_fssm_spv_err_ir_summary_with_cap(&program, 0x10, false, 64);
    assert!(tight.len() <= 64, "tight len={}: {tight}", tight.len());
    assert!(tight.ends_with("..."), "tight expected ellipsis: {tight}");
}

#[test]
fn format_inst_operand_summary_covers_scalar_mask_valu_literal_and_attr() {
    let decode_words = |words: &[u32]| {
        let bytes: Vec<u8> = words.iter().copied().flat_map(u32::to_le_bytes).collect();
        gfx10::decode(&bytes).expect("decode")
    };
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| {
        0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    };
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vintrp = |op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32| {
        0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
    };
    let words = [
        sop1(0x03, 0, 1),        // s_mov_b32 s0, s1
        sop1(0x03, 106, 128),    // s_mov_b32 vcc_lo, 0
        sop1(0x03, 126, 255),    // s_mov_b32 exec_lo, lit(0x12345678)
        0x1234_5678u32,          // literal payload
        sop1(0x03, 124, 129),    // s_mov_b32 m0, 1
        sop1(0x04, 106, 126),    // s_mov_b64 vcc, exec
        vop1(0x02, 4, 256 + 7),  // v_readfirstlane_b32 s4, v7
        sop2(0x15, 106, 126, 2), // s_andn2_b64 vcc, exec, s[2:3]
        vintrp(0, 8, 1, 2, 0),   // v_interp_p1_f32 v8, v0, attr1.z
        S_ENDPGM,
    ];
    let decoded = decode_words(&words);
    assert_eq!(
        format_inst_operand_summary(&decoded[0], false),
        "s_mov_b32(s0<-s1)"
    );
    assert_eq!(
        format_inst_operand_summary(&decoded[1], false),
        "s_mov_b32(vcc_lo<-const(0))"
    );
    assert_eq!(
        format_inst_operand_summary(&decoded[2], false),
        "s_mov_b32(exec_lo<-lit)"
    );
    assert_eq!(
        format_inst_operand_summary(&decoded[3], false),
        "s_mov_b32(m0<-const(1))"
    );
    assert_eq!(
        format_inst_operand_summary(&decoded[4], true),
        "s_mov_b64(vcc<-exec)"
    );
    assert_eq!(
        format_inst_operand_summary(&decoded[5], false),
        "v_readfirstlane_b32(s4<-v7)"
    );
    assert_eq!(
        format_inst_operand_summary(&decoded[6], true),
        "s_andn2_b64(vcc<-exec,s[2:3])"
    );
    assert_eq!(
        format_inst_operand_summary(&decoded[7], false),
        "v_interp_p1_f32(v8<-v0,attr1.z)"
    );
    for inst in &decoded {
        let s = format_inst_operand_summary(inst, true);
        assert!(s.len() <= 160, "operand summary exceeded cap: {s}");
        assert!(!s.contains('/') && !s.contains('\\') && !s.contains('\n'));
    }
}

#[test]
fn format_fssm_exp_target_diag_and_fail_closed_validation() {
    let mut raw = vec![0u8; 0x120];
    raw[0x100..0x104].copy_from_slice(&0xCAFE_BABEu32.to_le_bytes());
    raw[0x110..0x114].copy_from_slice(&0xDEAD_C0DEu32.to_le_bytes());
    let hdr = FssmDiagHeader::from_raw(&raw, 6, 0x110, 0x118);
    let osg = vec![DxbcSignatureElement {
        semantic_name: "SV_Position".to_string(),
        semantic_index: 0,
        system_value_type: 1,
        component_type: 3,
        register: 0,
        mask: 0xF,
        read_write_mask: 0,
    }];
    let osg_summary = format_osg_summary(&osg);
    let line = format_fssm_exp_target_diag(ShaderStage::Vertex, 13, &osg_summary, hdr, &raw);
    assert_eq!(
        line,
        "[nyxia-d3d12] fssm_exp_target_diag stage=vertex target=13 osg=[SV_Position0:sv=1:r0:m0xf:rw0x0] hdr={sec=6,code_off=0x110,ud_off=0x0,ud_cnt=0} hdr_100_160=[0xcafebabe,0x00000000,0x00000000,0x00000000]"
    );
    assert!(!line.contains("0xdeadc0de"));

    // Validation stays strictly fail-closed for vertex targets 9, 13, 14, 15.
    let enc_exp = |target: u32| -> Vec<u8> {
        [0xF800_0801u32 | (target << 4), 0x0000_0000u32, S_ENDPGM]
            .into_iter()
            .flat_map(|w| w.to_le_bytes())
            .collect()
    };
    let dummy_unpacked = UnpackedFssm {
        stage: Some(ShaderStage::Vertex),
        xbch_version: XBCH_VERSION,
        fssm_version: FSSM_VERSION,
        body_len: raw.len().saturating_sub(16) as u32,
        section_count: 6,
        code_off: 0x110,
        code_size: 0x0C,
        code_end: 0x11C,
        user_data: Vec::new(),
        table1: Vec::new(),
        raw: raw.clone(),
        isa: Vec::new(),
    };
    for bad_target in [9u32, 13, 14, 15] {
        let prog = ir::build(&enc_exp(bad_target), false, 256).expect("build bad exp");
        let err = validate_stage_exports(
            &prog,
            ShaderStage::Vertex,
            &dummy_unpacked,
            &osg_summary,
            [false; 3],
        );
        assert!(
            matches!(
                err,
                Err(ShaderBridgeError::Unsupported(
                    "NOBC FSSM unsupported exp target for stage"
                ))
            ),
            "target {bad_target} should fail closed, got {err:?}"
        );
    }
    for ok_target in [12u32, 32] {
        let prog = ir::build(&enc_exp(ok_target), false, 256).expect("build ok exp");
        assert!(
            validate_stage_exports(
                &prog,
                ShaderStage::Vertex,
                &dummy_unpacked,
                &osg_summary,
                [false; 3],
            )
            .is_ok(),
            "target {ok_target} should be accepted"
        );
    }
    // Allocated slot masks allow only their matching pos1..pos3 target and keep exp null closed.
    let prog_pos1 = ir::build(&enc_exp(13), false, 256).expect("build pos1");
    assert!(
        validate_stage_exports(
            &prog_pos1,
            ShaderStage::Vertex,
            &dummy_unpacked,
            &osg_summary,
            [true, false, false],
        )
        .is_ok()
    );
    let prog_pos2 = ir::build(&enc_exp(14), false, 256).expect("build pos2");
    assert!(matches!(
        validate_stage_exports(
            &prog_pos2,
            ShaderStage::Vertex,
            &dummy_unpacked,
            &osg_summary,
            [true, false, false],
        ),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM unsupported exp target for stage"
        ))
    ));
    assert!(
        validate_stage_exports(
            &prog_pos2,
            ShaderStage::Vertex,
            &dummy_unpacked,
            &osg_summary,
            [true, true, false],
        )
        .is_ok()
    );
    let prog_null = ir::build(&enc_exp(9), false, 256).expect("build null");
    assert!(matches!(
        validate_stage_exports(
            &prog_null,
            ShaderStage::Vertex,
            &dummy_unpacked,
            &osg_summary,
            [true, true, true],
        ),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM unsupported exp target for stage"
        ))
    ));
}

const FSSM_EXP_TARGET_CHILD_ENV: &str = "NYXIA_FSSM_EXP_TARGET_CHILD";

#[test]
fn fssm_exp_target_diag_child_runner() {
    if std::env::var_os(FSSM_EXP_TARGET_CHILD_ENV).is_none() {
        return;
    }
    let raw = vec![0u8; 0x110];
    let dummy = UnpackedFssm {
        stage: Some(ShaderStage::Vertex),
        xbch_version: XBCH_VERSION,
        fssm_version: FSSM_VERSION,
        body_len: raw.len().saturating_sub(16) as u32,
        section_count: 3,
        code_off: 0x110,
        code_size: 0,
        code_end: 0x110,
        user_data: Vec::new(),
        table1: Vec::new(),
        raw,
        isa: Vec::new(),
    };
    let osg = "SV_Position0:sv=1:r0:m0xf:rw0x0";
    // Emit target 13 twice (dedups to 1), target 9 once, and fragment target 10 once.
    maybe_emit_fssm_exp_target_diag(ShaderStage::Vertex, 13, osg, &dummy);
    maybe_emit_fssm_exp_target_diag(ShaderStage::Vertex, 13, osg, &dummy);
    maybe_emit_fssm_exp_target_diag(ShaderStage::Vertex, 9, osg, &dummy);
    maybe_emit_fssm_exp_target_diag(ShaderStage::Fragment, 10, osg, &dummy);
}

#[test]
fn fssm_exp_target_diag_trace_enabled_dedups_and_disabled_emits_nothing() {
    let exe = std::env::current_exe().expect("current test executable");
    let disabled = std::process::Command::new(&exe)
        .args([
            "--exact",
            "nobc_fssm::tests::fssm_exp_target_diag_child_runner",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(FSSM_EXP_TARGET_CHILD_ENV, "1")
        .env_remove("NYXIA_TRACE_D3D12")
        .output()
        .expect("spawn disabled child");
    assert!(disabled.status.success());
    let disabled_stderr = String::from_utf8_lossy(&disabled.stderr);
    assert!(
        !disabled_stderr.contains("fssm_exp_target_diag"),
        "disabled trace emitted exp target diag:\n{disabled_stderr}"
    );

    let enabled = std::process::Command::new(&exe)
        .args([
            "--exact",
            "nobc_fssm::tests::fssm_exp_target_diag_child_runner",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(FSSM_EXP_TARGET_CHILD_ENV, "1")
        .env("NYXIA_TRACE_D3D12", "1")
        .output()
        .expect("spawn enabled child");
    assert!(enabled.status.success());
    let enabled_stderr = String::from_utf8_lossy(&enabled.stderr);
    let lines: Vec<&str> = enabled_stderr
        .lines()
        .filter(|l| l.starts_with("[nyxia-d3d12] fssm_exp_target_diag "))
        .collect();
    assert_eq!(
        lines.len(),
        3,
        "expected 3 deduped lines:\n{enabled_stderr}"
    );
    assert!(lines[0].contains("stage=vertex target=13 osg=[SV_Position0:sv=1:r0:m0xf:rw0x0]"));
    assert!(lines[1].contains("stage=vertex target=9 "));
    assert!(lines[2].contains("stage=fragment target=10 "));
    for line in lines {
        assert!(line.contains("hdr_100_160=[0x00000000,0x00000000,0x00000000,0x00000000]"));
    }
}

#[test]
fn non_valu_load_scratch_vgprs_prove_and_negative_cases_fail_closed() {
    use crate::dxbc::parse_dxbc_container;
    use crate::shader::SPIRV_MAGIC;

    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    let exp_mrt0_done = |v0: u32, v1: u32, v2: u32, v3: u32| {
        [
            0xF800_0000 | (1 << 11) | (0 << 4) | 0xF,
            (v3 << 24) | (v2 << 16) | (v1 << 8) | v0,
        ]
    };
    // MUBUF: op in [24:18], offen bit 12; w1: vaddr[7:0], vdata[15:8], srsrc(>>2)[20:16], soffset[31:24].
    let mubuf = |op: u32, vdata: u32, vaddr: u32, srsrc: u32, soff: u32, offen: bool, glc: bool| {
        let w0 = 0xE000_0000 | (op << 18) | (u32::from(glc) << 14) | (u32::from(offen) << 12);
        let w1 = (soff << 24) | ((srsrc / 4) << 16) | (vdata << 8) | vaddr;
        [w0, w1]
    };
    // GLOBAL: seg=2 in [15:14], op in [24:18], glc bit 16.
    let global_mem = |op: u32, vdst: u32, vaddr: u32, vdata: u32, saddr: u32, glc: bool| {
        let w0 = 0xDC00_0000 | (2 << 14) | (op << 18) | (u32::from(glc) << 16);
        let w1 = (vdst << 24) | (saddr << 16) | (vdata << 8) | vaddr;
        [w0, w1]
    };
    // MIMG: op in [24:18], dmask[11:8], dim[5:3], r128 bit 15, glc bit 13.
    let mimg = |op: u32,
                vdata: u32,
                vaddr: u32,
                srsrc: u32,
                ssamp: u32,
                dmask: u32,
                dim: u32,
                glc: bool| {
        let w0 = 0xF000_0000 | (op << 18) | (dmask << 8) | (dim << 3) | (u32::from(glc) << 13);
        let w1 = ((ssamp / 4) << 21) | ((srsrc / 4) << 16) | (vdata << 8) | vaddr;
        [w0, w1]
    };
    // DS: op in [25:18]; w1: vdst[31:24], data0[15:8], addr[7:0].
    let ds = |op: u32, vdst: u32, vaddr: u32, vdata0: u32| {
        let w0 = 0xD800_0000 | (op << 18);
        let w1 = (vdst << 24) | (vdata0 << 8) | vaddr;
        [w0, w1]
    };
    let vintrp = |op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32| {
        0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
    };

    let unpacked_frag = UnpackedFssm {
        stage: Some(ShaderStage::Fragment),
        xbch_version: XBCH_VERSION,
        fssm_version: FSSM_VERSION,
        body_len: 0,
        section_count: 0,
        code_off: 0,
        code_size: 0,
        code_end: 0,
        user_data: Vec::new(),
        table1: Vec::new(),
        raw: Vec::new(),
        isa: Vec::new(),
    };
    let unpacked_vert = UnpackedFssm {
        stage: Some(ShaderStage::Vertex),
        ..unpacked_frag.clone()
    };
    let covered_all = [true; FIRST_SPECIAL_SGPR as usize];

    let (dxbc_frag, _) = build_synthetic_nobc_dxbc(
        ShaderStage::Fragment,
        &[S_ENDPGM],
        &[("SV_Position", 1, 3, 0, 0x1, 0x1)],
        &[("SV_Target", 0, 3, 0, 0xF, 0xF)],
    );
    let container_frag = parse_dxbc_container(&dxbc_frag).expect("parse frag container");
    let (dxbc_vert, _) = build_synthetic_nobc_dxbc(
        ShaderStage::Vertex,
        &[S_ENDPGM],
        &[("SV_VertexID", 0, 1, 0, 0x1, 0x1)],
        &[("SV_Position", 1, 3, 0, 0xF, 0xF)],
    );
    let container_vert = parse_dxbc_container(&dxbc_vert).expect("parse vert container");

    // 1. Positive: Fragment and Vertex scratch VGPR v8 (>= hw_vgprs) conditionally
    //    initialized by each non-VALU load encoding and read via phi.
    let load_cases: [(&str, [u32; 2]); 4] = [
        ("buffer_load_dword", mubuf(0x0C, 8, 2, 0, 128, true, false)),
        ("global_load_dword", global_mem(0x0C, 8, 2, 0, 0, false)),
        ("image_sample", mimg(0x20, 8, 2, 0, 8, 0x1, 0, false)),
        ("ds_read_b32", ds(0x36, 8, 2, 0)),
    ];
    for (label, load_inst) in load_cases {
        // Fragment: v2 is SV_Position.x (hw_vgprs = 3), v8 is scratch.
        let mut frag_words = vec![0xBF88_0002]; // s_cbranch_execz +2 -> exp
        frag_words.extend_from_slice(&load_inst);
        frag_words.extend_from_slice(&exp_mrt0_done(8, 2, 2, 2));
        frag_words.push(S_ENDPGM);
        let frag_bytes = words_to_bytes(&frag_words);
        let dec = gfx10::decode(&frag_bytes).unwrap_or_else(|e| panic!("decode frag {label}: {e}"));
        let prog =
            ir::build(&frag_bytes, false, 256).unwrap_or_else(|e| panic!("ir frag {label}: {e}"));
        let reads = collect_real_source_reads_inner(
            &prog,
            &dec,
            frag_bytes.len(),
            ShaderStage::Fragment,
            &[],
            &covered_all,
        );
        assert!(
            reads.vgprs.contains(&8),
            "{label} frag phi should include entry v8 in real_vgpr_reads"
        );
        let (inputs, hw) = derive_stage_inputs_with_hw_vgprs(
            &prog,
            &container_frag,
            ShaderStage::Fragment,
            &reads.vgprs,
            &reads.sgprs,
            None,
            &unpacked_frag,
        )
        .unwrap_or_else(|e| panic!("frag {label} should prove v8 scratch: {e:?}"));
        assert_eq!(hw, Some(3), "frag {label} hw_vgprs");
        assert_eq!(
            inputs.iter().map(|(_, i)| *i).collect::<Vec<_>>(),
            vec![Input::Position(0)],
            "frag {label} io_inputs"
        );

        // Verify the low-VGPR negative case (writing v1 < hw_vgprs=3) fails closed.
        let low_load = match label {
            "buffer_load_dword" => mubuf(0x0C, 1, 2, 0, 128, true, false),
            "global_load_dword" => global_mem(0x0C, 1, 2, 0, 0, false),
            "image_sample" => mimg(0x20, 1, 2, 0, 8, 0x1, 0, false),
            "ds_read_b32" => ds(0x36, 1, 2, 0),
            _ => unreachable!(),
        };
        let mut low_words = vec![0xBF88_0002];
        low_words.extend_from_slice(&low_load);
        low_words.extend_from_slice(&exp_mrt0_done(1, 2, 2, 2));
        low_words.push(S_ENDPGM);
        let low_bytes = words_to_bytes(&low_words);
        let low_dec = gfx10::decode(&low_bytes).expect("decode frag low");
        let low_prog = ir::build(&low_bytes, false, 256).expect("ir frag low");
        let low_reads = collect_real_source_reads_inner(
            &low_prog,
            &low_dec,
            low_bytes.len(),
            ShaderStage::Fragment,
            &[],
            &covered_all,
        );
        assert!(
            matches!(
                derive_stage_inputs_with_hw_vgprs(
                    &low_prog,
                    &container_frag,
                    ShaderStage::Fragment,
                    &low_reads.vgprs,
                    &low_reads.sgprs,
                    None,
                    &unpacked_frag,
                ),
                Err(ShaderBridgeError::Unsupported(
                    "NOBC FSSM fragment VGPR input mapping unavailable"
                ))
            ),
            "frag low VGPR v1 via {label} must fail closed"
        );
    }

    // Vertex: v0 is SV_VertexID (hw_vgprs = 4), v8 is scratch via buffer_load/global_load/image_sample/ds_read.
    let vert_cases: [(&str, [u32; 2]); 4] = [
        ("buffer_load_dword", mubuf(0x0C, 8, 0, 0, 128, true, false)),
        ("global_load_dword", global_mem(0x0C, 8, 0, 0, 0, false)),
        ("image_sample", mimg(0x20, 8, 0, 0, 8, 0x1, 0, false)),
        ("ds_read_b32", ds(0x36, 8, 0, 0)),
    ];
    for (label, load_inst) in vert_cases {
        let mut vert_words = vec![0xBF88_0002];
        vert_words.extend_from_slice(&load_inst);
        vert_words.extend_from_slice(&[
            0xF800_0000 | (1 << 11) | (12 << 4) | 0xF,
            (8 << 24) | (8 << 16) | (8 << 8) | 0,
        ]);
        vert_words.push(S_ENDPGM);
        let vert_bytes = words_to_bytes(&vert_words);
        let dec = gfx10::decode(&vert_bytes).expect("decode vert");
        let prog = ir::build(&vert_bytes, false, 256).expect("ir vert");
        let reads = collect_real_source_reads_inner(
            &prog,
            &dec,
            vert_bytes.len(),
            ShaderStage::Vertex,
            &[],
            &covered_all,
        );
        let (inputs, hw) = derive_stage_inputs_with_hw_vgprs(
            &prog,
            &container_vert,
            ShaderStage::Vertex,
            &reads.vgprs,
            &reads.sgprs,
            None,
            &unpacked_vert,
        )
        .unwrap_or_else(|e| panic!("vert {label} should prove v8 scratch: {e:?}"));
        assert_eq!(hw, Some(4), "vert {label} hw_vgprs");
        assert_eq!(
            inputs.iter().map(|(_, i)| *i).collect::<Vec<_>>(),
            vec![Input::VertexId],
            "vert {label} io_inputs"
        );
    }

    // 2. Full end-to-end compile + SPIR-V validation for conditional v_interp_p1_f32
    //    and image_sample scratch VGPRs.
    let mut isa_vintrp_scratch = vec![
        0xBF88_0001,           // s_cbranch_execz +1 -> exp
        vintrp(0, 8, 0, 0, 0), // v_interp_p1_f32 v8, v0, attr0.x
    ];
    isa_vintrp_scratch.extend_from_slice(&exp_mrt0_done(8, 8, 8, 8));
    isa_vintrp_scratch.push(S_ENDPGM);
    isa_vintrp_scratch.push(S_CODE_END);
    let (dxbc_vi, dxil_vi) = build_synthetic_nobc_dxbc(
        ShaderStage::Fragment,
        &isa_vintrp_scratch,
        &[("TEXCOORD", 0, 3, 0, 0x1, 0x1)],
        &[("SV_Target", 0, 3, 0, 0xF, 0xF)],
    );
    let container_vi = parse_dxbc_container(&dxbc_vi).expect("parse FS vintrp scratch");
    let spv_vi = compile_nobc_fssm_to_spirv(&container_vi, &dxil_vi, ShaderStage::Fragment, None)
        .expect("FS conditional v_interp_p1_f32 scratch v8 should compile");
    assert_eq!(spv_vi[0], SPIRV_MAGIC);
    validate_spirv_if_available(&spv_vi);

    // 3. Full end-to-end compile for Fragment conditional image_sample scratch v8..v11
    //    with bound SRV/sampler user-data table.
    let mut isa_img_scratch = vec![
        0xBF88_0002, // s_cbranch_execz +2 -> exp
    ];
    isa_img_scratch.extend_from_slice(&mimg(0x20, 8, 2, 0, 8, 0xF, 1, false));
    isa_img_scratch.extend_from_slice(&exp_mrt0_done(8, 9, 10, 11));
    isa_img_scratch.push(S_ENDPGM);
    isa_img_scratch.push(S_CODE_END);
    let img_isa = words_to_bytes(&isa_img_scratch);
    let img_code_off = FSSM_USER_DATA_HEADER_BYTES;
    let img_code_end = img_code_off + img_isa.len();
    let mut img_fssm = vec![0u8; img_code_end];
    img_fssm[0x00..0x04].copy_from_slice(&FSSM_MAGIC);
    img_fssm[0x04..0x08].copy_from_slice(&FSSM_VERSION.to_le_bytes());
    img_fssm[0x10..0x14].copy_from_slice(&3u32.to_le_bytes());
    img_fssm[0xC0..0xC4].copy_from_slice(&(img_code_off as u32).to_le_bytes());
    img_fssm[0xC8..0xCC].copy_from_slice(&(img_isa.len() as u32).to_le_bytes());
    img_fssm[0xE8..0xEC].copy_from_slice(&(img_code_end as u32).to_le_bytes());
    img_fssm[img_code_off..img_code_end].copy_from_slice(&img_isa);
    // Attach minimal user-data entries covering s[0:7] (param 0) and s[8:11] (param 1).
    let ud_off = img_fssm.len();
    for (param, count, root_off, sgpr) in [(0u32, 8u32, 0u32, 0u32), (1u32, 4u32, 8u32, 8u32)] {
        for word in [param, count, root_off, sgpr, 0u32] {
            img_fssm.extend_from_slice(&word.to_le_bytes());
        }
    }
    let body_len = (img_fssm.len() - 16) as u32;
    img_fssm[0x08..0x0C].copy_from_slice(&body_len.to_le_bytes());
    img_fssm[0xF0..0xF4].copy_from_slice(&(ud_off as u32).to_le_bytes());
    img_fssm[0xFC..0x100].copy_from_slice(&2u32.to_le_bytes());
    let (dxbc_img, dxil_img) = {
        use flate2::Compression;
        use flate2::write::ZlibEncoder;
        use std::io::Write as _;

        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&img_fssm).expect("zlib write");
        let compressed = enc.finish().expect("zlib finish");
        let mut xbch = vec![0u8; XBCH_HEADER_BYTES + compressed.len()];
        xbch[0x00..0x04].copy_from_slice(&XBCH_MAGIC);
        xbch[0x04..0x08].copy_from_slice(&XBCH_VERSION.to_le_bytes());
        xbch[0x08..0x0C].copy_from_slice(&(compressed.len() as u32).to_le_bytes());
        xbch[0x10..0x14].copy_from_slice(&(img_fssm.len() as u32).to_le_bytes());
        xbch[XBCH_HEADER_BYTES..].copy_from_slice(&compressed);

        let total_dxil_len = 24 + NOBC_MAGIC.len() + xbch.len();
        let mut dxil = Vec::with_capacity(total_dxil_len);
        dxil.extend_from_slice(&(6u32 << 4).to_le_bytes());
        dxil.extend_from_slice(&(total_dxil_len.div_ceil(4) as u32).to_le_bytes());
        dxil.extend_from_slice(b"DXIL");
        dxil.extend_from_slice(&0x0001_0000u32.to_le_bytes());
        dxil.extend_from_slice(&16u32.to_le_bytes());
        dxil.extend_from_slice(&(NOBC_MAGIC.len() as u32).to_le_bytes());
        dxil.extend_from_slice(&NOBC_MAGIC);
        dxil.extend_from_slice(&xbch);

        let chunks: [(&[u8; 4], Vec<u8>); 3] = [
            (
                b"ISG1",
                build_synthetic_sig_chunk(&[("SV_Position", 1, 3, 0, 0xF, 0x3)]),
            ),
            (
                b"OSG1",
                build_synthetic_sig_chunk(&[("SV_Target", 0, 3, 0, 0xF, 0xF)]),
            ),
            (b"DXIL", dxil.clone()),
        ];
        let header_len = 32 + 4 * chunks.len();
        let mut body = Vec::new();
        let mut offsets = Vec::new();
        for (fourcc, payload) in &chunks {
            offsets.push((header_len + body.len()) as u32);
            body.extend_from_slice(*fourcc);
            body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            body.extend_from_slice(payload);
        }
        let mut dxbc = Vec::with_capacity(header_len + body.len());
        dxbc.extend_from_slice(b"DXBC");
        dxbc.extend_from_slice(&[0u8; 16]);
        dxbc.extend_from_slice(&1u32.to_le_bytes());
        dxbc.extend_from_slice(&((header_len + body.len()) as u32).to_le_bytes());
        dxbc.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
        for off in offsets {
            dxbc.extend_from_slice(&off.to_le_bytes());
        }
        dxbc.extend_from_slice(&body);
        (dxbc, dxil)
    };
    let container_img = parse_dxbc_container(&dxbc_img).expect("parse FS img scratch");
    let spv_img =
        compile_nobc_fssm_to_spirv(&container_img, &dxil_img, ShaderStage::Fragment, None)
            .expect("FS conditional image_sample scratch v8..v11 should compile");
    assert_eq!(spv_img[0], SPIRV_MAGIC);
    validate_spirv_if_available(&spv_img);

    // 4. Negative: store/atomic data reads, overlapping address reads, and
    //    implicit accumulator reads on unmapped v8 MUST fail closed.
    let bad_non_valu_cases: [(&str, [u32; 2]); 9] = [
        ("buffer_store_dword", mubuf(0x1C, 8, 2, 0, 128, true, false)),
        (
            "buffer_atomic_add_glc",
            mubuf(0x32, 8, 2, 0, 128, true, true),
        ),
        ("global_store_dword", global_mem(0x1C, 0, 2, 8, 0, false)),
        ("global_atomic_add_glc", global_mem(0x32, 8, 2, 8, 0, true)),
        (
            "global_load_addr_overlap",
            global_mem(0x0C, 8, 8, 0, 0, false),
        ),
        ("image_store", mimg(0x08, 8, 2, 0, 8, 0x1, 0, false)),
        ("image_atomic_add_glc", mimg(0x11, 8, 2, 0, 8, 0x1, 0, true)),
        ("ds_write_b32", ds(0x0D, 0, 2, 8)),
        ("ds_read_addr_overlap", ds(0x36, 8, 8, 0)),
    ];
    for (label, bad_inst) in bad_non_valu_cases {
        let mut words = vec![0xBF88_0002];
        words.extend_from_slice(&bad_inst);
        words.extend_from_slice(&exp_mrt0_done(2, 2, 2, 2));
        words.push(S_ENDPGM);
        let bytes = words_to_bytes(&words);
        let dec = gfx10::decode(&bytes).unwrap_or_else(|e| panic!("decode bad {label}: {e}"));
        let prog = ir::build(&bytes, false, 256).unwrap_or_else(|e| panic!("ir bad {label}: {e}"));
        let reads = collect_real_source_reads_inner(
            &prog,
            &dec,
            bytes.len(),
            ShaderStage::Fragment,
            &[],
            &covered_all,
        );
        assert!(
            matches!(
                derive_stage_inputs_with_hw_vgprs(
                    &prog,
                    &container_frag,
                    ShaderStage::Fragment,
                    &reads.vgprs,
                    &reads.sgprs,
                    None,
                    &unpacked_frag,
                ),
                Err(ShaderBridgeError::Unsupported(
                    "NOBC FSSM fragment VGPR input mapping unavailable"
                ))
            ),
            "bad case {label} must fail closed"
        );
    }

    // Implicit VALU accumulator (v_fmac_f32 v8, v2, v2) and v_interp_p2_f32 accumulator
    // reading entry v8 directly must fail closed via `inst_reads_vgpr_as_real_source`.
    for (label, acc_inst) in [
        ("v_fmac_f32", vop2(0x2B, 8, 256 + 2, 2)),
        ("v_interp_p2_f32", vintrp(1, 8, 0, 0, 1)),
    ] {
        let mut words = vec![acc_inst];
        words.extend_from_slice(&exp_mrt0_done(8, 2, 2, 2));
        words.push(S_ENDPGM);
        let bytes = words_to_bytes(&words);
        let prog = ir::build(&bytes, false, 256).unwrap_or_else(|e| panic!("ir acc {label}: {e}"));
        let mut forced_reads = BTreeSet::new();
        forced_reads.insert(2u8);
        forced_reads.insert(8u8);
        assert!(
            matches!(
                derive_stage_inputs_with_hw_vgprs(
                    &prog,
                    &container_frag,
                    ShaderStage::Fragment,
                    &forced_reads,
                    &BTreeSet::new(),
                    None,
                    &unpacked_frag,
                ),
                Err(ShaderBridgeError::Unsupported(
                    "NOBC FSSM fragment VGPR input mapping unavailable"
                ))
            ),
            "accumulator {label} reading entry v8 must fail closed"
        );
    }
}

#[test]
fn fragment_sv_position_base_offset_and_mask_expansion_respect_front_face() {
    use crate::dxbc::parse_dxbc_container;
    use crate::shader::SPIRV_MAGIC;

    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vintrp = |op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32| {
        0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
    };
    let exp_mrt0_done = |v0: u32, v1: u32, v2: u32, v3: u32| {
        [
            0xF800_0000 | (1 << 11) | (0 << 4) | 0xF,
            (v3 << 24) | (v2 << 16) | (v1 << 8) | v0,
        ]
    };
    let has_builtin = |spv: &[u32], builtin: u32| -> bool {
        let mut idx = 5;
        while idx < spv.len() {
            let wc = (spv[idx] >> 16) as usize;
            let op = spv[idx] & 0xFFFF;
            let ops = &spv[idx + 1..idx + wc];
            if op == 71 && ops.len() >= 3 && ops[1] == 11 && ops[2] == builtin {
                return true;
            }
            idx += wc;
        }
        false
    };
    let unpacked_frag = UnpackedFssm {
        stage: Some(ShaderStage::Fragment),
        xbch_version: XBCH_VERSION,
        fssm_version: FSSM_VERSION,
        body_len: 0,
        section_count: 0,
        code_off: 0,
        code_size: 0,
        code_end: 0,
        user_data: Vec::new(),
        table1: Vec::new(),
        raw: Vec::new(),
        isa: Vec::new(),
    };
    let covered = [false; FIRST_SPECIAL_SGPR as usize];

    // 1. No barycentrics, SV_Position (mask=0xF, rw=0x7), reads ONLY v4 (.z):
    //    must select base=2 and map v2..v4 -> Position(0..=2).
    let mut isa_v4_only = Vec::new();
    isa_v4_only.extend_from_slice(&exp_mrt0_done(4, 4, 4, 4));
    isa_v4_only.push(S_ENDPGM);
    isa_v4_only.push(S_CODE_END);
    let (dxbc_v4, dxil_v4) = build_synthetic_nobc_dxbc(
        ShaderStage::Fragment,
        &isa_v4_only,
        &[("SV_Position", 1, 3, 0, 0xF, 0x7)],
        &[("SV_Target", 0, 3, 0, 0xF, 0xF)],
    );
    let container_v4 = parse_dxbc_container(&dxbc_v4).expect("parse v4 only");
    let v4_bytes = words_to_bytes(&isa_v4_only[..isa_v4_only.len() - 1]);
    let v4_dec = gfx10::decode(&v4_bytes).expect("decode v4 only");
    let v4_prog = ir::build(&v4_bytes, false, 256).expect("ir v4 only");
    let v4_reads = collect_real_source_reads_inner(
        &v4_prog,
        &v4_dec,
        v4_bytes.len(),
        ShaderStage::Fragment,
        &[],
        &covered,
    );
    let (v4_inputs, v4_hw) = derive_stage_inputs_with_hw_vgprs(
        &v4_prog,
        &container_v4,
        ShaderStage::Fragment,
        &v4_reads.vgprs,
        &v4_reads.sgprs,
        None,
        &unpacked_frag,
    )
    .expect("derive v4 only");
    assert_eq!(v4_hw, Some(5));
    assert_eq!(
        v4_inputs.iter().map(|(_, i)| *i).collect::<Vec<_>>(),
        vec![Input::Position(2)]
    );
    let spv_v4 = compile_nobc_fssm_to_spirv(&container_v4, &dxil_v4, ShaderStage::Fragment, None)
        .expect("FS rw=0x7 no-bary reading only v4 should compile");
    assert_eq!(spv_v4[0], SPIRV_MAGIC);
    assert!(has_builtin(&spv_v4, 15), "expected FragCoord");
    validate_spirv_if_available(&spv_v4);

    // 2. SV_Position (mask=0xF, rw=0x3), no SV_IsFrontFace, reading v4 (both
    //    with and without barycentrics): expands pos_mask to 0xF and maps v4 -> Position(2).
    for with_bary in [false, true] {
        let mut isa_exp = Vec::new();
        if with_bary {
            isa_exp.push(vintrp(0, 6, 0, 0, 0));
            isa_exp.push(vintrp(1, 6, 0, 0, 1));
            isa_exp.extend_from_slice(&exp_mrt0_done(6, 4, 4, 4));
        } else {
            isa_exp.extend_from_slice(&exp_mrt0_done(4, 4, 4, 4));
        }
        isa_exp.push(S_ENDPGM);
        isa_exp.push(S_CODE_END);
        let (dxbc_exp, dxil_exp) = build_synthetic_nobc_dxbc(
            ShaderStage::Fragment,
            &isa_exp,
            &[("SV_Position", 1, 3, 0, 0xF, 0x3)],
            &[("SV_Target", 0, 3, 0, 0xF, 0xF)],
        );
        let container_exp = parse_dxbc_container(&dxbc_exp).expect("parse expand");
        let spv_exp =
            compile_nobc_fssm_to_spirv(&container_exp, &dxil_exp, ShaderStage::Fragment, None)
                .unwrap_or_else(|e| panic!("expand with_bary={with_bary} should compile: {e:?}"));
        assert_eq!(spv_exp[0], SPIRV_MAGIC);
        assert!(has_builtin(&spv_exp, 15), "expected FragCoord");
        validate_spirv_if_available(&spv_exp);
    }

    // 3. SV_Position (mask=0xF, rw=0x7) + SV_IsFrontFace (rw=0x1):
    //    read_write_mask keeps governing packing so v2..v4 -> Position(0..=2) and v5 -> FrontFace.
    let mut isa_ff = vec![vop1(1, 6, 256 + 4), vop1(1, 7, 256 + 5)];
    isa_ff.extend_from_slice(&exp_mrt0_done(6, 7, 7, 7));
    isa_ff.push(S_ENDPGM);
    isa_ff.push(S_CODE_END);
    let (dxbc_ff, dxil_ff) = build_synthetic_nobc_dxbc(
        ShaderStage::Fragment,
        &isa_ff,
        &[
            ("SV_Position", 1, 3, 0, 0xF, 0x7),
            ("SV_IsFrontFace", 9, 1, 1, 0x1, 0x1),
        ],
        &[("SV_Target", 0, 3, 0, 0xF, 0xF)],
    );
    let container_ff = parse_dxbc_container(&dxbc_ff).expect("parse ff packing");
    let ff_bytes = words_to_bytes(&isa_ff[..isa_ff.len() - 1]);
    let ff_dec = gfx10::decode(&ff_bytes).expect("decode ff packing");
    let ff_prog = ir::build(&ff_bytes, false, 256).expect("ir ff packing");
    let ff_reads = collect_real_source_reads_inner(
        &ff_prog,
        &ff_dec,
        ff_bytes.len(),
        ShaderStage::Fragment,
        &[],
        &covered,
    );
    let (ff_inputs, ff_hw) = derive_stage_inputs_with_hw_vgprs(
        &ff_prog,
        &container_ff,
        ShaderStage::Fragment,
        &ff_reads.vgprs,
        &ff_reads.sgprs,
        None,
        &unpacked_frag,
    )
    .expect("derive ff packing");
    assert_eq!(ff_hw, Some(6));
    assert_eq!(
        ff_inputs.iter().map(|(_, i)| *i).collect::<Vec<_>>(),
        vec![Input::Position(2), Input::FrontFace]
    );
    let spv_ff = compile_nobc_fssm_to_spirv(&container_ff, &dxil_ff, ShaderStage::Fragment, None)
        .expect("FS rw=0x7 + SV_IsFrontFace should compile");
    assert!(has_builtin(&spv_ff, 15), "expected FragCoord");
    assert!(has_builtin(&spv_ff, 17), "expected FrontFacing");
    validate_spirv_if_available(&spv_ff);

    // 4. Negative: SV_Position (mask=0xF, rw=0x3) + SV_IsFrontFace must NOT expand to cover v5.
    let mut isa_ff_oob = Vec::new();
    isa_ff_oob.extend_from_slice(&exp_mrt0_done(5, 5, 5, 5));
    isa_ff_oob.push(S_ENDPGM);
    isa_ff_oob.push(S_CODE_END);
    let (dxbc_ff_oob, dxil_ff_oob) = build_synthetic_nobc_dxbc(
        ShaderStage::Fragment,
        &isa_ff_oob,
        &[
            ("SV_Position", 1, 3, 0, 0xF, 0x3),
            ("SV_IsFrontFace", 9, 1, 1, 0x1, 0x1),
        ],
        &[("SV_Target", 0, 3, 0, 0xF, 0xF)],
    );
    let container_ff_oob = parse_dxbc_container(&dxbc_ff_oob).expect("parse ff oob");
    assert!(matches!(
        compile_nobc_fssm_to_spirv(&container_ff_oob, &dxil_ff_oob, ShaderStage::Fragment, None),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM fragment VGPR input mapping unavailable"
        ))
    ));
}

#[test]
fn fragment_copied_barycentric_resolves_emits_entry_and_rejects_bad_defs() {
    use crate::dxbc::parse_dxbc_container;
    use crate::shader::SPIRV_MAGIC;

    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    let vintrp = |op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32| {
        0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
    };
    let exp_mrt0_done = |v0: u32, v1: u32, v2: u32, v3: u32| {
        [
            0xF800_0000 | (1 << 11) | (0 << 4) | 0xF,
            (v3 << 24) | (v2 << 16) | (v1 << 8) | v0,
        ]
    };
    let unpacked_frag = UnpackedFssm {
        stage: Some(ShaderStage::Fragment),
        xbch_version: XBCH_VERSION,
        fssm_version: FSSM_VERSION,
        body_len: 0,
        section_count: 0,
        code_off: 0,
        code_size: 0,
        code_end: 0,
        user_data: Vec::new(),
        table1: Vec::new(),
        raw: Vec::new(),
        isa: Vec::new(),
    };
    let (dxbc_empty, _) = build_synthetic_nobc_dxbc(
        ShaderStage::Fragment,
        &[S_ENDPGM],
        &[],
        &[("SV_Target", 0, 3, 0, 0xF, 0xF)],
    );
    let container_empty = parse_dxbc_container(&dxbc_empty).expect("parse empty FS");
    let (dxbc_pos, _) = build_synthetic_nobc_dxbc(
        ShaderStage::Fragment,
        &[S_ENDPGM],
        &[("SV_Position", 1, 3, 0, 0xF, 0x3)],
        &[("SV_Target", 0, 3, 0, 0xF, 0xF)],
    );
    let container_pos = parse_dxbc_container(&dxbc_pos).expect("parse pos FS");

    // 1. Plain copy v_mov_b32 v14, v1 feeding v_interp_p2_f32 compiles cleanly
    //    and emits BOTH entry barycentrics even when real_vgpr_reads omits them.
    let mut isa_copy = vec![
        vop1(1, 14, 256 + 1),  // v_mov_b32 v14, v1
        vintrp(0, 4, 0, 0, 0), // v_interp_p1_f32 v4, v0, attr0.x
        vintrp(1, 4, 0, 0, 14),
    ];
    isa_copy.extend_from_slice(&exp_mrt0_done(4, 4, 4, 4));
    isa_copy.push(S_ENDPGM);
    isa_copy.push(S_CODE_END);

    let (dxbc_copy, dxil_copy) = build_synthetic_nobc_dxbc(
        ShaderStage::Fragment,
        &isa_copy,
        &[("SV_Position", 1, 3, 0, 0xF, 0x3)],
        &[("SV_Target", 0, 3, 0, 0xF, 0xF)],
    );
    let container_copy = parse_dxbc_container(&dxbc_copy).expect("parse copied bary");
    let spv_copy =
        compile_nobc_fssm_to_spirv(&container_copy, &dxil_copy, ShaderStage::Fragment, None)
            .expect("copied barycentric shader should compile");
    assert_eq!(spv_copy[0], SPIRV_MAGIC);
    validate_spirv_if_available(&spv_copy);

    let copy_bytes = words_to_bytes(&isa_copy[..isa_copy.len() - 1]);
    let copy_prog = ir::build(&copy_bytes, false, 256).expect("ir copied bary");
    let (copy_inputs, copy_hw) = derive_stage_inputs_with_hw_vgprs(
        &copy_prog,
        &container_pos,
        ShaderStage::Fragment,
        &BTreeSet::new(), // deliberately omit v0/v1
        &BTreeSet::new(),
        None,
        &unpacked_frag,
    )
    .expect("resolved entry barycentrics must emit even if absent from real_vgpr_reads");
    assert_eq!(copy_hw, Some(2));
    assert!(copy_inputs.iter().any(|(_, i)| matches!(
        i,
        Input::Barycentric {
            kind: Barycentric::PerspectiveCenter,
            index: 0
        }
    )));
    assert!(copy_inputs.iter().any(|(_, i)| matches!(
        i,
        Input::Barycentric {
            kind: Barycentric::PerspectiveCenter,
            index: 1
        }
    )));

    // 2. f16 Valu forms with copied v0 and v1 resolve and emit both entry barycentrics.
    let isa_f16_copy = words_to_bytes(&[
        vop1(1, 14, 256 + 0), // v_mov_b32 v14, v0
        vop1(1, 15, 256 + 1), // v_mov_b32 v15, v1
        0xD742_0004,
        0 | ((256 + 14) << 9), // v_interp_p1ll_f16 v4, v14, attr0.x
        0xD75A_0004,
        0 | ((256 + 15) << 9) | ((256 + 4) << 18), // v_interp_p2_f16 v4, v15, attr0.x, v4
        0xF800_080F,
        0x0404_0404,
        S_ENDPGM,
    ]);
    let f16_prog = ir::build(&isa_f16_copy, false, 256).expect("ir f16 copy");
    let (f16_inputs, f16_hw) = derive_stage_inputs_with_hw_vgprs(
        &f16_prog,
        &container_empty,
        ShaderStage::Fragment,
        &BTreeSet::new(),
        &BTreeSet::new(),
        None,
        &unpacked_frag,
    )
    .expect("f16 copied barycentrics should resolve");
    assert_eq!(f16_hw, Some(2));
    assert_eq!(f16_inputs.len(), 2);

    // 3. Single-origin phi (both branches copy v1 into v14) resolves to v1.
    let mut isa_single_phi = vec![
        0xBF88_0002,           // s_cbranch_execz +2 -> else
        vop1(1, 14, 256 + 1),  // then: v14 = v1
        0xBF82_0001,           // s_branch +1 -> merge
        vop1(1, 14, 256 + 1),  // else: v14 = v1
        vintrp(0, 4, 0, 0, 0), // merge: p1 v0
        vintrp(1, 4, 0, 0, 14),
    ];
    isa_single_phi.extend_from_slice(&exp_mrt0_done(4, 4, 4, 4));
    isa_single_phi.push(S_ENDPGM);
    isa_single_phi.push(S_CODE_END);
    let (dxbc_sp, dxil_sp) = build_synthetic_nobc_dxbc(
        ShaderStage::Fragment,
        &isa_single_phi,
        &[],
        &[("SV_Target", 0, 3, 0, 0xF, 0xF)],
    );
    let container_sp = parse_dxbc_container(&dxbc_sp).expect("parse single-origin phi");
    let spv_sp = compile_nobc_fssm_to_spirv(&container_sp, &dxil_sp, ShaderStage::Fragment, None)
        .expect("single-origin phi barycentric copy should compile");
    assert_eq!(spv_sp[0], SPIRV_MAGIC);
    validate_spirv_if_available(&spv_sp);

    // 4. Loop-carried invariant copy phi (v14 copied from v1 before loop) resolves to v1.
    let mut isa_loop_phi = vec![
        vop1(1, 14, 256 + 1),   // [0] v_mov_b32 v14, v1
        vintrp(0, 4, 0, 0, 0),  // [1] loop: v_interp_p1_f32 v4, v0, attr0.x
        vintrp(1, 4, 0, 0, 14), // [2] v_interp_p2_f32 v4, v14, attr0.x
        0xBF89_FFFD,            // [3] s_cbranch_execnz -3 -> [1]
    ];
    isa_loop_phi.extend_from_slice(&exp_mrt0_done(4, 4, 4, 4));
    isa_loop_phi.push(S_ENDPGM);
    isa_loop_phi.push(S_CODE_END);
    let loop_bytes = words_to_bytes(&isa_loop_phi[..isa_loop_phi.len() - 1]);
    let loop_prog = ir::build(&loop_bytes, false, 256).expect("ir loop phi copy");
    let (loop_inputs, loop_hw) = derive_stage_inputs_with_hw_vgprs(
        &loop_prog,
        &container_empty,
        ShaderStage::Fragment,
        &BTreeSet::new(),
        &BTreeSet::new(),
        None,
        &unpacked_frag,
    )
    .expect("loop-carried invariant copy phi should resolve to v1");
    assert_eq!(loop_hw, Some(2));
    assert_eq!(loop_inputs.len(), 2);

    // 5. Negative cases: ambiguous multi-origin phi, non-copy ALU op, modified
    //    v_mov_b32 (-v1), constant mov, and non-(v0, v1) entry all fail closed.
    let neg_cases: [(&str, Vec<u32>); 6] = [
        (
            "ambiguous_multi_origin_phi",
            vec![
                0xBF88_0002,
                vop1(1, 14, 256 + 0), // then: v14 = v0
                0xBF82_0001,
                vop1(1, 14, 256 + 1), // else: v14 = v1
                vintrp(0, 4, 0, 0, 0),
                vintrp(1, 4, 0, 0, 14),
            ],
        ),
        (
            "non_copy_alu",
            vec![
                vop2(0x03, 14, 256 + 1, 0), // v_add_f32 v14, v1, v0
                vintrp(0, 4, 0, 0, 0),
                vintrp(1, 4, 0, 0, 14),
            ],
        ),
        (
            "negated_mov_e64",
            vec![
                0xD501_000E, // v_mov_b32_e64 v14, -v1
                0x2000_0101,
                vintrp(0, 4, 0, 0, 0),
                vintrp(1, 4, 0, 0, 14),
            ],
        ),
        (
            "const_mov",
            vec![
                vop1(1, 14, 0xF2), // v_mov_b32 v14, 1.0
                vintrp(0, 4, 0, 0, 0),
                vintrp(1, 4, 0, 0, 14),
            ],
        ),
        (
            "non_v0_v1_entry",
            vec![
                vop1(1, 14, 256 + 2), // v_mov_b32 v14, v2
                vintrp(0, 4, 0, 0, 0),
                vintrp(1, 4, 0, 0, 14),
            ],
        ),
        (
            "swapped_bary_i",
            vec![
                vop1(1, 14, 256 + 1), // v_mov_b32 v14, v1 fed into p1!
                vintrp(0, 4, 0, 0, 14),
            ],
        ),
    ];
    for (label, mut words) in neg_cases {
        words.extend_from_slice(&exp_mrt0_done(4, 4, 4, 4));
        words.push(S_ENDPGM);
        let bytes = words_to_bytes(&words);
        let dec = gfx10::decode(&bytes).unwrap_or_else(|e| panic!("decode neg {label}: {e}"));
        let prog = ir::build(&bytes, false, 256).unwrap_or_else(|e| panic!("ir neg {label}: {e}"));
        let reads = collect_real_source_reads_inner(
            &prog,
            &dec,
            bytes.len(),
            ShaderStage::Fragment,
            &[],
            &[false; FIRST_SPECIAL_SGPR as usize],
        );
        assert!(
            matches!(
                derive_stage_inputs_with_hw_vgprs(
                    &prog,
                    &container_empty,
                    ShaderStage::Fragment,
                    &reads.vgprs,
                    &reads.sgprs,
                    None,
                    &unpacked_frag,
                ),
                Err(ShaderBridgeError::Unsupported(
                    "NOBC FSSM fragment barycentric VGPR layout unexpected"
                ))
            ),
            "neg case {label} must fail closed with unexpected barycentric layout"
        );
    }

    // 6. Pure cyclic phi (synthetic IR: v14_a = phi(v14_b), v14_b = phi(v14_a)) fails closed.
    let base_bytes = words_to_bytes(&[vintrp(1, 4, 0, 0, 14), S_ENDPGM]);
    let mut cyc_prog = ir::build(&base_bytes, false, 256).expect("ir base for pure cycle");
    let v14_a = Value(9001);
    let v14_b = Value(9002);
    cyc_prog.inputs.retain(|&(r, _)| r != Reg::V(14));
    cyc_prog.blocks[0].insts[0].reads = cyc_prog.blocks[0].insts[0]
        .reads
        .iter()
        .map(|&(r, v)| if r == Reg::V(14) { (r, v14_a) } else { (r, v) })
        .collect();
    cyc_prog.blocks[0].phis.push(ir::Phi {
        reg: Reg::V(14),
        value: v14_a,
        args: vec![v14_b],
    });
    cyc_prog.blocks[0].phis.push(ir::Phi {
        reg: Reg::V(14),
        value: v14_b,
        args: vec![v14_a],
    });
    assert!(matches!(
        derive_stage_inputs_with_hw_vgprs(
            &cyc_prog,
            &container_empty,
            ShaderStage::Fragment,
            &BTreeSet::new(),
            &BTreeSet::new(),
            None,
            &unpacked_frag,
        ),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM fragment barycentric VGPR layout unexpected"
        ))
    ));
}

#[test]
fn nobc_fssm_position_outputs_clip_cull_and_fail_closed() {
    use std::io::Write as _;
    use std::process::{Command, Stdio};

    use flate2::Compression;
    use flate2::write::ZlibEncoder;

    use crate::dxbc::parse_dxbc_container;
    use crate::shader::SPIRV_MAGIC;

    // Element tuple: (name, semantic_index, sysval, comp_type, register, mask, rw_mask)
    let build_sig_indexed = |elements: &[(&str, u32, u32, u32, u32, u8, u8)]| -> Vec<u8> {
        let mut chunk = Vec::new();
        chunk.extend_from_slice(&(elements.len() as u32).to_le_bytes());
        chunk.extend_from_slice(&8u32.to_le_bytes());
        let mut str_table = Vec::new();
        let table_start = 8 + elements.len() * 32;
        for &(name, sem_idx, sysval, comp_type, register, mask, rw_mask) in elements {
            let name_off = (table_start + str_table.len()) as u32;
            str_table.extend_from_slice(name.as_bytes());
            str_table.push(0);
            chunk.extend_from_slice(&0u32.to_le_bytes()); // stream
            chunk.extend_from_slice(&name_off.to_le_bytes());
            chunk.extend_from_slice(&sem_idx.to_le_bytes());
            chunk.extend_from_slice(&sysval.to_le_bytes());
            chunk.extend_from_slice(&comp_type.to_le_bytes());
            chunk.extend_from_slice(&register.to_le_bytes());
            chunk.push(mask);
            chunk.push(rw_mask);
            chunk.extend_from_slice(&[0u8; 6]);
        }
        chunk.extend_from_slice(&str_table);
        while chunk.len() % 4 != 0 {
            chunk.push(0);
        }
        chunk
    };

    let build_dxbc = |stage: ShaderStage,
                      isa_words: &[u32],
                      osg1: &[(&str, u32, u32, u32, u32, u8, u8)],
                      psv0: Option<&[u8]>|
     -> Vec<u8> {
        let isa = words_to_bytes(isa_words);
        let code_off = FSSM_USER_DATA_HEADER_BYTES;
        let code_size = isa.len();
        let code_end = code_off + code_size;
        let mut fssm = vec![0u8; code_end];
        fssm[0x00..0x04].copy_from_slice(&FSSM_MAGIC);
        fssm[0x04..0x08].copy_from_slice(&FSSM_VERSION.to_le_bytes());
        fssm[0x08..0x0C].copy_from_slice(&((code_end - 16) as u32).to_le_bytes());
        fssm[0x10..0x14].copy_from_slice(&3u32.to_le_bytes());
        fssm[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
        fssm[0xC8..0xCC].copy_from_slice(&(code_size as u32).to_le_bytes());
        fssm[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
        fssm[0xF0..0xF4].copy_from_slice(&FSSM_NO_USER_DATA_OFFSET.to_le_bytes());
        fssm[code_off..code_end].copy_from_slice(&isa);

        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&fssm).expect("zlib write");
        let compressed = enc.finish().expect("zlib finish");

        let mut xbch = vec![0u8; XBCH_HEADER_BYTES + compressed.len()];
        xbch[0x00..0x04].copy_from_slice(&XBCH_MAGIC);
        xbch[0x04..0x08].copy_from_slice(&XBCH_VERSION.to_le_bytes());
        xbch[0x08..0x0C].copy_from_slice(&(compressed.len() as u32).to_le_bytes());
        xbch[0x10..0x14].copy_from_slice(&(fssm.len() as u32).to_le_bytes());
        xbch[XBCH_HEADER_BYTES..].copy_from_slice(&compressed);

        let stage_kind = match stage {
            ShaderStage::Vertex => 1u32,
            ShaderStage::Mesh => 13u32,
            _ => panic!("unexpected stage"),
        };
        let program_version = (stage_kind << 16) | (6u32 << 4);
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

        let mut chunks: Vec<(&[u8; 4], Vec<u8>)> = vec![(b"DXIL", dxil)];
        if !osg1.is_empty() {
            chunks.push((b"OSG1", build_sig_indexed(osg1)));
        }
        if let Some(p) = psv0 {
            chunks.push((b"PSV0", p.to_vec()));
        }
        let header_len = 32 + 4 * chunks.len();
        let mut body = Vec::new();
        let mut offsets = Vec::new();
        for (fourcc, payload) in &chunks {
            offsets.push((header_len + body.len()) as u32);
            body.extend_from_slice(*fourcc);
            body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            body.extend_from_slice(payload);
        }
        let total_len = header_len + body.len();
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(b"DXBC");
        out.extend_from_slice(&[0u8; 20]);
        out.extend_from_slice(&(total_len as u32).to_le_bytes());
        out.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
        for off in offsets {
            out.extend_from_slice(&off.to_le_bytes());
        }
        out.extend_from_slice(&body);
        out
    };

    let validate_spirv = |words: &[u32], label: &str| {
        assert_eq!(words[0], SPIRV_MAGIC, "{label}: bad SPIR-V magic");
        if let Ok(mut child) = Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            child
                .stdin
                .take()
                .expect("stdin")
                .write_all(&words_to_bytes(words))
                .expect("write spirv");
            let out = child.wait_with_output().expect("wait spirv-val");
            assert!(
                out.status.success(),
                "{label}: spirv-val failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    };

    // Returns the array length of a decorated `BuiltIn` variable/member if present.
    let find_builtin_array_len = |words: &[u32], builtin: u32| -> Option<u32> {
        let mut const_u32: HashMap<u32, u32> = HashMap::new();
        let mut array_len: HashMap<u32, u32> = HashMap::new();
        let mut ptr_to_pointee: HashMap<u32, u32> = HashMap::new();
        let mut var_to_type: HashMap<u32, u32> = HashMap::new();
        let mut struct_members: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut found_var: Option<u32> = None;
        let mut found_member: Option<(u32, u32)> = None;

        let mut i = 5usize;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let op = words[i] & 0xFFFF;
            if wc == 0 || i + wc > words.len() {
                break;
            }
            match op {
                // OpConstant
                43 if wc >= 4 => {
                    const_u32.insert(words[i + 2], words[i + 3]);
                }
                // OpTypeArray
                28 if wc >= 4 => {
                    if let Some(&len) = const_u32.get(&words[i + 3]) {
                        array_len.insert(words[i + 1], len);
                    }
                }
                // OpTypePointer
                32 if wc >= 4 => {
                    ptr_to_pointee.insert(words[i + 1], words[i + 3]);
                }
                // OpTypeStruct
                30 if wc >= 2 => {
                    struct_members.insert(words[i + 1], words[i + 2..i + wc].to_vec());
                }
                // OpVariable
                59 if wc >= 4 => {
                    var_to_type.insert(words[i + 2], words[i + 1]);
                }
                // OpDecorate <id> BuiltIn <builtin>
                71 if wc >= 4 && words[i + 2] == 11 && words[i + 3] == builtin => {
                    found_var = Some(words[i + 1]);
                }
                // OpMemberDecorate <struct_id> <member> BuiltIn <builtin>
                72 if wc >= 5 && words[i + 3] == 11 && words[i + 4] == builtin => {
                    found_member = Some((words[i + 1], words[i + 2]));
                }
                _ => {}
            }
            i += wc;
        }
        if let Some(vid) = found_var
            && let Some(&ptr_ty) = var_to_type.get(&vid)
            && let Some(&pointee) = ptr_to_pointee.get(&ptr_ty)
        {
            return array_len.get(&pointee).copied();
        }
        if let Some((sid, midx)) = found_member
            && let Some(members) = struct_members.get(&sid)
            && let Some(&mty) = members.get(midx as usize)
        {
            return array_len.get(&mty).copied();
        }
        None
    };

    let exp =
        |target: u32, mask: u32, done: bool, v0: u32, v1: u32, v2: u32, v3: u32| -> [u32; 2] {
            [
                0xF800_0000 | (u32::from(done) << 11) | (target << 4) | (mask & 0xF),
                (v3 << 24) | (v2 << 16) | (v1 << 8) | v0,
            ]
        };
    let v_mov_1f = |vdst: u32| [0x7E00_02FF | (vdst << 17), 0x3F80_0000];
    let elem = |name: &'static str, idx: u32, sv: u32, reg: u32, mask: u8, rw_mask: u8| {
        (name, idx, sv, 3u32, reg, mask, rw_mask)
    };
    const BUILTIN_CLIP_DISTANCE: u32 = 3;
    const BUILTIN_CULL_DISTANCE: u32 = 4;

    // 1. Vertex SV_ClipDistance0 -> exp pos1 (target 13), BuiltIn ClipDistance[1],
    // ignoring OSG1 read_write_mask (which marks never-written channels).
    {
        let mut isa = Vec::new();
        isa.extend_from_slice(&v_mov_1f(0));
        isa.extend_from_slice(&exp(13, 0x1, false, 0, 0, 0, 0));
        isa.extend_from_slice(&exp(12, 0xF, true, 0, 0, 0, 0));
        isa.push(S_ENDPGM);
        let osg = [
            elem("SV_Position", 0, 1, 0, 0xF, 0x0),
            elem("SV_ClipDistance", 0, 2, 1, 0x1, 0xE),
        ];
        let dxbc = build_dxbc(ShaderStage::Vertex, &isa, &osg, None);
        let c = parse_dxbc_container(&dxbc).expect("parse vs clip");
        let spv = compile_nobc_fssm_to_spirv(&c, c.dxil_bytes.unwrap(), ShaderStage::Vertex, None)
            .expect("compile vs clip");
        validate_spirv(&spv, "vs_clip0");
        assert_eq!(find_builtin_array_len(&spv, BUILTIN_CLIP_DISTANCE), Some(1));
        assert_eq!(find_builtin_array_len(&spv, BUILTIN_CULL_DISTANCE), None);
    }

    // 2. Mesh SV_ClipDistance0 -> exp pos1 (target 13), MeshEXT + BuiltIn ClipDistance[1].
    {
        let mut isa = vec![
            0xBEFC_03FF,
            0x0000_1003, // s_mov_b32 m0, (1 << 12) | 3
            0xBF90_0009, // s_sendmsg MSG_GS_ALLOC_REQ
            0x7E00_02FF,
            0x0002_0100, // v_mov_b32 v0, (0, 1, 2)
            0x7E02_02FF,
            0x3F80_0000, // v_mov_b32 v1, 1.0f
        ];
        isa.extend_from_slice(&exp(20, 0x1, false, 0, 0, 0, 0));
        isa.extend_from_slice(&exp(13, 0x1, false, 1, 1, 1, 1));
        isa.extend_from_slice(&exp(12, 0xF, true, 1, 1, 1, 1));
        isa.push(S_ENDPGM);
        let psv0 = make_synthetic_psv0_mesh(0, 3, 1, [32, 1, 1]);
        let osg = [
            elem("SV_Position", 0, 1, 0, 0xF, 0x0),
            elem("SV_ClipDistance", 0, 2, 1, 0x1, 0x0),
        ];
        let dxbc = build_dxbc(ShaderStage::Mesh, &isa, &osg, Some(&psv0));
        let c = parse_dxbc_container(&dxbc).expect("parse mesh clip");
        let spv = compile_nobc_fssm_to_spirv(&c, c.dxil_bytes.unwrap(), ShaderStage::Mesh, None)
            .expect("compile mesh clip");
        validate_spirv(&spv, "mesh_clip0");
        assert!(spirv_has_exec_model(&spv, 5365));
        assert_eq!(find_builtin_array_len(&spv, BUILTIN_CLIP_DISTANCE), Some(1));
    }

    // 3. Vertex multi-vector SV_ClipDistance0 (mask 0xF) + SV_ClipDistance1 (mask 0x1) -> pos1 + pos2.
    {
        let mut isa = Vec::new();
        isa.extend_from_slice(&v_mov_1f(0));
        isa.extend_from_slice(&exp(13, 0xF, false, 0, 0, 0, 0));
        isa.extend_from_slice(&exp(14, 0x1, false, 0, 0, 0, 0));
        isa.extend_from_slice(&exp(12, 0xF, true, 0, 0, 0, 0));
        isa.push(S_ENDPGM);
        let osg = [
            elem("SV_Position", 0, 1, 0, 0xF, 0x0),
            elem("SV_ClipDistance", 0, 2, 1, 0xF, 0x0),
            elem("SV_ClipDistance", 1, 2, 2, 0x1, 0x0),
        ];
        let dxbc = build_dxbc(ShaderStage::Vertex, &isa, &osg, None);
        let c = parse_dxbc_container(&dxbc).expect("parse vs multi clip");
        let spv = compile_nobc_fssm_to_spirv(&c, c.dxil_bytes.unwrap(), ShaderStage::Vertex, None)
            .expect("compile vs multi clip");
        validate_spirv(&spv, "vs_clip_multi");
        assert_eq!(find_builtin_array_len(&spv, BUILTIN_CLIP_DISTANCE), Some(5));
    }

    // 4. Vertex ClipAndCull overlap: SV_ClipDistance0 (0x3) + SV_CullDistance0 (0x3) on pos1.
    {
        let mut isa = Vec::new();
        isa.extend_from_slice(&v_mov_1f(0));
        isa.extend_from_slice(&exp(13, 0x3, false, 0, 0, 0, 0));
        isa.extend_from_slice(&exp(12, 0xF, true, 0, 0, 0, 0));
        isa.push(S_ENDPGM);
        let osg = [
            elem("SV_Position", 0, 1, 0, 0xF, 0x0),
            elem("SV_ClipDistance", 0, 2, 1, 0x3, 0x0),
            elem("SV_CullDistance", 0, 3, 2, 0x3, 0x0),
        ];
        let dxbc = build_dxbc(ShaderStage::Vertex, &isa, &osg, None);
        let c = parse_dxbc_container(&dxbc).expect("parse vs clip_and_cull");
        let spv = compile_nobc_fssm_to_spirv(&c, c.dxil_bytes.unwrap(), ShaderStage::Vertex, None)
            .expect("compile vs clip_and_cull");
        validate_spirv(&spv, "vs_clip_and_cull");
        assert_eq!(find_builtin_array_len(&spv, BUILTIN_CLIP_DISTANCE), Some(2));
        assert_eq!(find_builtin_array_len(&spv, BUILTIN_CULL_DISTANCE), Some(2));
    }

    // 5. Vertex SV_CullDistance0 -> BuiltIn CullDistance[2].
    {
        let mut isa = Vec::new();
        isa.extend_from_slice(&v_mov_1f(0));
        isa.extend_from_slice(&exp(13, 0x3, false, 0, 0, 0, 0));
        isa.extend_from_slice(&exp(12, 0xF, true, 0, 0, 0, 0));
        isa.push(S_ENDPGM);
        let osg = [
            elem("SV_Position", 0, 1, 0, 0xF, 0x0),
            elem("SV_CullDistance", 0, 3, 1, 0x3, 0x0),
        ];
        let dxbc = build_dxbc(ShaderStage::Vertex, &isa, &osg, None);
        let c = parse_dxbc_container(&dxbc).expect("parse vs cull");
        let spv = compile_nobc_fssm_to_spirv(&c, c.dxil_bytes.unwrap(), ShaderStage::Vertex, None)
            .expect("compile vs cull");
        validate_spirv(&spv, "vs_cull0");
        assert_eq!(find_builtin_array_len(&spv, BUILTIN_CLIP_DISTANCE), None);
        assert_eq!(find_builtin_array_len(&spv, BUILTIN_CULL_DISTANCE), Some(2));
    }

    // 6. Negative fail-closed cases.
    let vs_pos1_isa: Vec<u32> = [
        v_mov_1f(0),
        exp(13, 0x1, false, 0, 0, 0, 0),
        exp(12, 0xF, true, 0, 0, 0, 0),
        [S_ENDPGM, S_ENDPGM],
    ]
    .concat();
    let vs_pos2_isa: Vec<u32> = [
        v_mov_1f(0),
        exp(14, 0x1, false, 0, 0, 0, 0),
        exp(12, 0xF, true, 0, 0, 0, 0),
        [S_ENDPGM, S_ENDPGM],
    ]
    .concat();
    let vs_null_isa: Vec<u32> = [
        v_mov_1f(0),
        exp(9, 0x1, false, 0, 0, 0, 0),
        exp(12, 0xF, true, 0, 0, 0, 0),
        [S_ENDPGM, S_ENDPGM],
    ]
    .concat();

    // exp pos1 without OSG1 clip/cull
    let dxbc_no_osg = build_dxbc(
        ShaderStage::Vertex,
        &vs_pos1_isa,
        &[elem("SV_Position", 0, 1, 0, 0xF, 0x0)],
        None,
    );
    let c = parse_dxbc_container(&dxbc_no_osg).unwrap();
    assert!(matches!(
        compile_nobc_fssm_to_spirv(&c, c.dxil_bytes.unwrap(), ShaderStage::Vertex, None),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM unsupported exp target for stage"
        ))
    ));

    // exp pos2 when only pos1 is configured
    let dxbc_pos2_unalloc = build_dxbc(
        ShaderStage::Vertex,
        &vs_pos2_isa,
        &[
            elem("SV_Position", 0, 1, 0, 0xF, 0x0),
            elem("SV_ClipDistance", 0, 2, 1, 0x3, 0x0),
        ],
        None,
    );
    let c = parse_dxbc_container(&dxbc_pos2_unalloc).unwrap();
    assert!(matches!(
        compile_nobc_fssm_to_spirv(&c, c.dxil_bytes.unwrap(), ShaderStage::Vertex, None),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM unsupported exp target for stage"
        ))
    ));

    // exp null (target 9) fails closed even with clip configured
    let dxbc_null = build_dxbc(
        ShaderStage::Vertex,
        &vs_null_isa,
        &[
            elem("SV_Position", 0, 1, 0, 0xF, 0x0),
            elem("SV_ClipDistance", 0, 2, 1, 0x1, 0x0),
        ],
        None,
    );
    let c = parse_dxbc_container(&dxbc_null).unwrap();
    assert!(matches!(
        compile_nobc_fssm_to_spirv(&c, c.dxil_bytes.unwrap(), ShaderStage::Vertex, None),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM unsupported exp target for stage"
        ))
    ));

    // Sparse non-prefix masks fail closed.
    for sparse_mask in [0x0u8, 0x2, 0x4, 0x5, 0x8] {
        let osg = [
            elem("SV_Position", 0, 1, 0, 0xF, 0x0),
            elem("SV_ClipDistance", 0, 2, 1, sparse_mask, 0x0),
        ];
        let dxbc = build_dxbc(ShaderStage::Vertex, &vs_pos1_isa, &osg, None);
        let c = parse_dxbc_container(&dxbc).unwrap();
        assert!(
            matches!(
                compile_nobc_fssm_to_spirv(&c, c.dxil_bytes.unwrap(), ShaderStage::Vertex, None),
                Err(ShaderBridgeError::Unsupported(
                    "NOBC FSSM clip/cull OSG1 mask must be non-empty prefix-contiguous"
                ))
            ),
            "sparse mask {sparse_mask:#x} should fail closed"
        );
    }

    // Duplicate semantic, semantic_index > 1, combined > 8, and RT/VP array index fail closed.
    let err_cases: &[(&str, Vec<(&str, u32, u32, u32, u32, u8, u8)>, &str)] = &[
        (
            "duplicate",
            vec![
                elem("SV_ClipDistance", 0, 2, 1, 0x1, 0x0),
                elem("SV_ClipDistance", 0, 2, 2, 0x1, 0x0),
            ],
            "NOBC FSSM duplicate clip/cull OSG1 semantic",
        ),
        (
            "index_out_of_range",
            vec![elem("SV_ClipDistance", 2, 2, 1, 0x1, 0x0)],
            "NOBC FSSM clip/cull semantic index out of range",
        ),
        (
            "combined_gt_8",
            vec![
                elem("SV_ClipDistance", 0, 2, 1, 0xF, 0x0),
                elem("SV_ClipDistance", 1, 2, 2, 0x1, 0x0),
                elem("SV_CullDistance", 0, 3, 3, 0xF, 0x0),
            ],
            "NOBC FSSM combined clip and cull distance count exceeds 8",
        ),
        (
            "clip_with_rt_array_index",
            vec![
                elem("SV_ClipDistance", 0, 2, 1, 0x1, 0x0),
                elem("SV_RenderTargetArrayIndex", 0, 4, 2, 0x1, 0x0),
            ],
            "NOBC FSSM position output with array/viewport index unsupported",
        ),
        (
            "rt_array_index_only_exp_pos1",
            vec![elem("SV_RenderTargetArrayIndex", 0, 4, 1, 0x1, 0x0)],
            "NOBC FSSM unsupported exp target for stage",
        ),
        (
            "viewport_array_index_only_exp_pos1",
            vec![elem("SV_ViewportArrayIndex", 0, 5, 1, 0x1, 0x0)],
            "NOBC FSSM unsupported exp target for stage",
        ),
    ];
    for (label, osg, expected_msg) in err_cases {
        let mut full_osg = vec![elem("SV_Position", 0, 1, 0, 0xF, 0x0)];
        full_osg.extend_from_slice(osg);
        let dxbc = build_dxbc(ShaderStage::Vertex, &vs_pos1_isa, &full_osg, None);
        let c = parse_dxbc_container(&dxbc).unwrap();
        let res = compile_nobc_fssm_to_spirv(&c, c.dxil_bytes.unwrap(), ShaderStage::Vertex, None);
        assert!(
            matches!(res, Err(ShaderBridgeError::Unsupported(msg)) if msg == *expected_msg),
            "{label}: expected {expected_msg:?}, got {res:?}"
        );
    }

    // Fragment returns None even if clip/cull semantics appear in outputs.
    assert!(
        derive_position_outputs(
            &[DxbcSignatureElement {
                semantic_name: "SV_ClipDistance".to_string(),
                semantic_index: 0,
                system_value_type: 2,
                component_type: 3,
                register: 1,
                mask: 0x1,
                read_write_mask: 0,
            }],
            ShaderStage::Fragment,
        )
        .unwrap()
        .is_none()
    );
}

#[test]
fn gantry_d38c68f_scc_guarded_pc_rel_readfirstlane_emits_and_validates() {
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| {
        0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    };
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    let vop3 = |op: u32, vdst: u32, sdst: u32, s0: u32, s1: u32, s2: u32| -> [u32; 2] {
        [
            0xD400_0000 | (op << 16) | (sdst << 8) | vdst,
            (s2 << 18) | (s1 << 9) | s0,
        ]
    };
    let s_cbranch_scc0 = |simm16: i16| 0xBF84_0000 | (simm16 as u16 as u32);
    let s_cbranch_scc1 = |simm16: i16| 0xBF85_0000 | (simm16 as u16 as u32);
    let s_branch = |simm16: i16| 0xBF82_0000 | (simm16 as u16 as u32);
    let s_load_dword = |sdata: u32, sbase: u32, soffset: u32, imm: i32| -> [u32; 2] {
        [
            0xF400_0000 | (sdata << 6) | (sbase >> 1),
            (soffset << 25) | ((imm as u32) & 0x001F_FFFF),
        ]
    };
    let global_store_dword = |vaddr: u32, vdata: u32, saddr: u32| -> [u32; 2] {
        [0xDC70_8000, (saddr << 16) | (vdata << 8) | vaddr]
    };
    const NULL: u32 = gfx10_spv::gfx10::NULL as u32;
    const S_ENDPGM: u32 = 0xBF81_0000;
    const RODATA: [u32; 4] = [0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444];

    // Synthetic wave32 compute shader exercising PC-relative .rodata address
    // broadcast via v_readfirstlane_b32 under an SCC-guarded s_and_saveexec_b32.
    // Fails on gantry 265c022 and passes on d38c68f (gfx10-spv #76 / 91b190c).
    let build = |use_scc1: bool| -> Vec<u8> {
        let mut w = Vec::new();
        w.push(sop1(0x1F, 4, 0)); // s_getpc_b64 s[4:5] (pc+4 = 4)
        let lit = w.len() + 1;
        w.extend([sop2(0x00, 6, 4, 255), 0]); // s_add_u32 s6, s4, literal (&RODATA - 4)
        w.push(sop2(0x04, 7, 5, 0x80)); // s_addc_u32 s7, s5, 0
        w.push(sop1(0x03, 10, 0x80)); // s_mov_b32 s10, 0
        w.push(0x7D86_0082); // v_cmp_le_u32 vcc, 2, v0
        w.push(sop1(0x3C, 16, 106)); // s_and_saveexec_b32 s16, vcc
        let br = w.len();
        w.push(0);
        let skip = if use_scc1 {
            let s = w.len();
            w.push(0);
            Some(s)
        } else {
            None
        };
        let body = w.len();
        w.push(vop2(0x1A, 5, 0x82, 0)); // v_lshlrev_b32 v5, 2, v0
        w.extend(vop3(0x30F, 2, 106, 6, 256 + 5, 0)); // v_add_co_u32 v2, vcc, s6, v5
        w.push(vop1(0x01, 8, 0x80)); // v_mov_b32 v8, 0
        w.push(vop2(0x28, 3, 7, 8)); // v_add_co_ci_u32 v3, vcc, s7, v8
        w.push(vop1(0x02, 12, 256 + 2)); // v_readfirstlane_b32 s12, v2
        w.push(vop1(0x02, 13, 256 + 3)); // v_readfirstlane_b32 s13, v3
        w.extend(s_load_dword(10, 12, NULL, 0)); // s_load_dword s10, s[12:13], null, 0
        let end = w.len();
        if let Some(s) = skip {
            w[br] = s_cbranch_scc1((body - br - 1) as i16);
            w[s] = s_branch((end - s - 1) as i16);
        } else {
            w[br] = s_cbranch_scc0((end - br - 1) as i16);
        }
        w.push(sop1(0x03, 126, 16)); // s_mov_b32 exec_lo, s16
        w.push(vop1(0x01, 4, 10)); // v_mov_b32 v4, s10
        w.push(vop2(0x1A, 9, 0x82, 0)); // v_lshlrev_b32 v9, 2, v0
        w.extend(global_store_dword(9, 4, 0)); // global_store_dword v9, v4, s[0:1]
        w.push(S_ENDPGM);
        let rodata_byte_off = w.len() * 4;
        w[lit] = (rodata_byte_off - 4) as u32;
        w.extend(RODATA);
        w.into_iter().flat_map(u32::to_le_bytes).collect()
    };

    let root_block = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root layout");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];

    for (label, use_scc1) in [("scc0", false), ("scc1", true)] {
        let code = build(use_scc1);
        let program = ir::build(&code, false, 1).expect("build synthetic IR");
        let mut inputs = Vec::new();
        if let Some(&(_, tid)) = program.inputs.iter().find(|(reg, _)| *reg == Reg::V(0)) {
            inputs.push((tid, Input::ThreadIdInGroup(0)));
        }
        let io = Io {
            inputs,
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        let module = emit_compute_root_with(
            &program,
            &io,
            &root_block,
            &bindings,
            [4, 1, 1],
            0,
            EmitOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{label}: expected emit_compute_root_with to succeed: {e}"));
        assert_eq!(module.words[0], crate::shader::SPIRV_MAGIC);
        validate_spirv_if_available(&module.words);
    }
}

fn spirv_has_opcode(words: &[u32], opcode: u32) -> bool {
    let mut i = 5usize;
    while i < words.len() {
        let header = words[i];
        let count = (header >> 16) as usize;
        if count == 0 {
            break;
        }
        if (header & 0xFFFF) == opcode {
            return true;
        }
        i = i.saturating_add(count);
    }
    false
}

#[test]
fn gantry_b13e15e_in_loop_all_exit_selection_emits_and_validates() {
    let s_mov_imm = |sdst: u32, imm: u32| 0xBE80_0300 | (sdst << 16) | (128 + imm);
    let s_add_u32_imm =
        |sdst: u32, ssrc0: u32, imm: u32| 0x8000_0000 | (sdst << 16) | ((128 + imm) << 8) | ssrc0;
    let s_cmp_eq_imm = |ssrc0: u32, imm: u32| 0xBF00_0000 | ((128 + imm) << 8) | ssrc0;
    let s_branch = |simm16: i16| 0xBF82_0000 | (simm16 as u16 as u32);
    let s_cbranch_scc1 = |simm16: i16| 0xBF85_0000 | (simm16 as u16 as u32);
    let v_mov_b32 = |vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (0x01 << 9) | src0;
    let global_store_dword = |vaddr: u32, vdata: u32, saddr: u32| -> [u32; 2] {
        [0xDC70_8000, (saddr << 16) | (vdata << 8) | vaddr]
    };
    const OP_UNREACHABLE: u32 = 255;
    const S_ENDPGM: u32 = 0xBF81_0000;

    // Synthetic wave32 compute shader with an all-exit selection inside a
    // synthetic multi-exit outer loop: ArmA exits to E1/Continue(outer) and ArmB
    // contains an inner multi-exit loop whose join exits to E2/Continue(outer),
    // requiring an OpUnreachable synthetic selection merge.
    // Fails on gantry d38c68f and passes on b13e15e (gfx10-spv #81 / #85).
    let mut words = vec![
        s_mov_imm(4, 0),         //  0: s4 = 0 (outer counter)
        s_mov_imm(5, 0),         //  1: s5 = 0 (accumulator)
        s_mov_imm(6, 0),         //  2: s6 = 0 (inner counter)
        s_add_u32_imm(4, 4, 1),  //  3: H: s4 += 1
        s_cmp_eq_imm(4, 3),      //  4: if s4 == 3 goto E1
        s_cbranch_scc1(22),      //  5: -> E1 (28)
        s_cmp_eq_imm(0, 0),      //  6: SelH: if s0 == 0 goto ArmB else ArmA
        s_cbranch_scc1(4),       //  7: -> ArmB (12)
        s_add_u32_imm(5, 5, 1),  //  8: ArmA: s5 += 1
        s_cmp_eq_imm(1, 0),      //  9: if s1 == 0 goto E1
        s_cbranch_scc1(17),      // 10: -> E1 (28)
        s_branch(-9),            // 11: -> H (3)
        s_mov_imm(6, 0),         // 12: ArmB: s6 = 0
        s_add_u32_imm(6, 6, 1),  // 13: IH: s6 += 1
        s_cmp_eq_imm(6, 2),      // 14: if s6 == 2 goto I1
        s_cbranch_scc1(4),       // 15: -> I1 (20)
        s_add_u32_imm(5, 5, 10), // 16: IL: s5 += 10
        s_cmp_eq_imm(1, 0),      // 17: if s1 == 0 goto I2
        s_cbranch_scc1(3),       // 18: -> I2 (22)
        s_branch(-7),            // 19: -> IH (13)
        s_add_u32_imm(5, 5, 2),  // 20: I1: s5 += 2
        s_branch(2),             // 21: -> IJ (24)
        s_add_u32_imm(5, 5, 5),  // 22: I2: s5 += 5
        s_branch(0),             // 23: -> IJ (24)
        s_add_u32_imm(5, 5, 3),  // 24: IJ: s5 += 3
        s_cmp_eq_imm(4, 2),      // 25: if s4 == 2 goto E2
        s_cbranch_scc1(3),       // 26: -> E2 (30)
        s_branch(-25),           // 27: -> H (3)
        s_add_u32_imm(5, 5, 40), // 28: E1: s5 += 40
        s_branch(2),             // 29: -> J (32)
        s_add_u32_imm(5, 5, 60), // 30: E2: s5 += 60
        s_branch(0),             // 31: -> J (32)
        v_mov_b32(0, 128),       // 32: J: v0 = 0
        v_mov_b32(1, 5),         // 33: v1 = s5
    ];
    words.extend(global_store_dword(0, 1, 2)); // 34..36: store to s[2:3]
    words.push(S_ENDPGM); // 36

    let code: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let program = ir::build(&code, false, 0).expect("build synthetic IR");
    let root_block = RootBlock::layout(&[RootShape::Constants(4)], false).expect("root layout");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
        (2u8, SgprBinding::Constant { field: 0, dword: 2 }),
        (3u8, SgprBinding::Constant { field: 0, dword: 3 }),
    ];
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute_root_with(
        &program,
        &io,
        &root_block,
        &bindings,
        [1, 1, 1],
        0,
        EmitOptions::default(),
    )
    .expect("expected in-loop all-exit selection to emit");
    assert_eq!(module.words[0], crate::shader::SPIRV_MAGIC);
    assert!(
        spirv_has_opcode(&module.words, OP_UNREACHABLE),
        "expected OpUnreachable for synthetic in-loop all-exit selection merge"
    );
    validate_spirv_if_available(&module.words);
}

#[test]
fn gantry_b13e15e_in_loop_all_exit_multi_exit_inner_loop_emits_and_validates() {
    let s_mov_imm = |sdst: u32, imm: u32| 0xBE80_0300 | (sdst << 16) | (128 + imm);
    let s_add_u32 =
        |sdst: u32, ssrc0: u32, ssrc1: u32| 0x8000_0000 | (sdst << 16) | (ssrc1 << 8) | ssrc0;
    let s_add_u32_imm =
        |sdst: u32, ssrc0: u32, imm: u32| 0x8000_0000 | (sdst << 16) | ((128 + imm) << 8) | ssrc0;
    let s_cmp_eq_imm = |ssrc0: u32, imm: u32| 0xBF00_0000 | ((128 + imm) << 8) | ssrc0;
    let s_branch = |simm16: i16| 0xBF82_0000 | (simm16 as u16 as u32);
    let s_cbranch_scc1 = |simm16: i16| 0xBF85_0000 | (simm16 as u16 as u32);
    let v_mov_b32 = |vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (0x01 << 9) | src0;
    let global_store_dword = |vaddr: u32, vdata: u32, saddr: u32| -> [u32; 2] {
        [0xDC70_8000, (saddr << 16) | (vdata << 8) | vaddr]
    };
    const OP_UNREACHABLE: u32 = 255;
    const S_ENDPGM: u32 = 0xBF81_0000;

    // Synthetic wave32 compute shader with a multi-exit inner loop inside a
    // synthetic multi-exit outer loop where both inner dispatch arms branch to
    // Continue(outer) and Merge(outer).
    // Fails on gantry d38c68f and passes on b13e15e (gfx10-spv #82 / #86).
    let mut words = vec![
        s_mov_imm(4, 0),         //  0: s4 = 0 (outer counter)
        s_mov_imm(5, 0),         //  1: s5 = 0 (accumulator)
        s_mov_imm(7, 3),         //  2: s7 = 3 (live value updated in inner body)
        s_add_u32_imm(4, 4, 1),  //  3: OH: s4 += 1
        s_cmp_eq_imm(4, 3),      //  4: if s4 == 3 goto E0
        s_cbranch_scc1(18),      //  5: -> E0 (24)
        s_mov_imm(6, 0),         //  6: s6 = 0 (inner counter)
        s_add_u32_imm(6, 6, 1),  //  7: IH: s6 += 1
        s_cmp_eq_imm(6, 2),      //  8: if s6 == 2 goto ArmB
        s_cbranch_scc1(4),       //  9: -> ArmB (14)
        s_add_u32(7, 7, 4),      // 10: IL: s7 += s4
        s_cmp_eq_imm(0, 0),      // 11: if s0 == 0 goto ArmA
        s_cbranch_scc1(6),       // 12: -> ArmA (19)
        s_branch(-7),            // 13: -> IH (7)
        s_add_u32(5, 5, 7),      // 14: ArmB: s5 += s7
        s_add_u32_imm(5, 5, 10), // 15: s5 += 10
        s_cmp_eq_imm(1, 0),      // 16: if s1 == 0 goto E2
        s_cbranch_scc1(11),      // 17: -> E2 (29)
        s_branch(-16),           // 18: -> OH (3)
        s_add_u32(5, 5, 7),      // 19: ArmA: s5 += s7
        s_add_u32_imm(5, 5, 20), // 20: s5 += 20
        s_cmp_eq_imm(1, 1),      // 21: if s1 == 1 goto E1
        s_cbranch_scc1(3),       // 22: -> E1 (26)
        s_branch(-21),           // 23: -> OH (3)
        s_add_u32_imm(5, 5, 40), // 24: E0: s5 += 40
        s_branch(6),             // 25: -> J (32)
        s_add_u32(5, 5, 7),      // 26: E1: s5 += s7
        s_add_u32_imm(5, 5, 55), // 27: s5 += 55
        s_branch(3),             // 28: -> J (32)
        s_add_u32(5, 5, 7),      // 29: E2: s5 += s7
        s_add_u32_imm(5, 5, 60), // 30: s5 += 60
        s_branch(0),             // 31: -> J (32)
        v_mov_b32(0, 128),       // 32: J: v0 = 0
        v_mov_b32(1, 5),         // 33: v1 = s5
    ];
    words.extend(global_store_dword(0, 1, 2)); // 34..36: store to s[2:3]
    words.push(S_ENDPGM); // 36

    let code: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let program = ir::build(&code, false, 0).expect("build synthetic IR");
    let root_block = RootBlock::layout(&[RootShape::Constants(4)], false).expect("root layout");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
        (2u8, SgprBinding::Constant { field: 0, dword: 2 }),
        (3u8, SgprBinding::Constant { field: 0, dword: 3 }),
    ];
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute_root_with(
        &program,
        &io,
        &root_block,
        &bindings,
        [1, 1, 1],
        0,
        EmitOptions::default(),
    )
    .expect("expected in-loop all-exit multi-exit inner loop to emit");
    assert_eq!(module.words[0], crate::shader::SPIRV_MAGIC);
    assert!(
        spirv_has_opcode(&module.words, OP_UNREACHABLE),
        "expected OpUnreachable for synthetic multi-exit dispatch merge"
    );
    validate_spirv_if_available(&module.words);
}

#[test]
fn gantry_b13e15e_spilled_table_ptr32_const_hi_pair_emits_and_validates() {
    let s_mov_const = |sdst: u32, src0: u32| 0xBE80_0300 | (sdst << 16) | src0;
    let s_mov_lit = |sdst: u32, lit: u32| -> [u32; 2] { [0xBE80_03FF | (sdst << 16), lit] };
    let s_cmp_eq_u32 = |src0: u32, src1: u32| 0xBF00_0000 | (src1 << 8) | src0;
    let s_branch = |simm16: i16| 0xBF82_0000 | (simm16 as u16 as u32);
    let s_cbranch_scc0 = |simm16: i16| 0xBF84_0000 | (simm16 as u16 as u32);
    let v_writelane = |vdst: u32, ssrc0: u32, ssrc1: u32| -> [u32; 2] {
        [
            0xD761_0000 | (vdst & 0xFF),
            ((ssrc1 & 0x1FF) << 9) | (ssrc0 & 0x1FF),
        ]
    };
    let v_readlane = |sdst: u32, vsrc0: u32, ssrc1: u32| -> [u32; 2] {
        [
            0xD760_0000 | (sdst & 0xFF),
            ((ssrc1 & 0x1FF) << 9) | ((256 + vsrc0) & 0x1FF),
        ]
    };
    let v_mov_b32 = |vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (0x01 << 9) | src0;
    let s_load = |op: u32, sdata: u32, sbase: u32, offset: i32| -> [u32; 2] {
        [
            0xF400_0000 | (op << 18) | (sdata << 6) | (sbase >> 1),
            ((gfx10_spv::gfx10::NULL as u32) << 25) | ((offset as u32) & 0x001F_FFFF),
        ]
    };
    let global_store_dword = |vaddr: u32, vdata: u32, saddr: u32, off: u32| -> [u32; 2] {
        [
            0xDC70_8000 | (off & 0x0FFF),
            (saddr << 16) | (vdata << 8) | vaddr,
        ]
    };
    const S_ENDPGM: u32 = 0xBF81_0000;

    // Synthetic wave32 compute shader that spills (s0: TablePtr32, s4: const 0)
    // across a branch diamond using constant-SGPR lane indices (keeping
    // v_writelane_b32/v_readlane_b32 in IR), then reloads and loads via s_load_dwordx8.
    // Fails on gantry d38c68f ("table pointer high word") and passes on b13e15e (gfx10-spv #83 / #84).
    let mut words = Vec::new();
    words.extend(s_mov_lit(6, 2)); // s6 = 2 (lo lane)
    words.extend(s_mov_lit(7, 3)); // s7 = 3 (hi lane)
    words.extend(s_mov_lit(8, 5)); // s8 = 5 (data lane)
    words.push(s_mov_const(4, 128)); // s4 = 0 (high word)
    words.push(s_cmp_eq_u32(1, 128)); // if s1 == 0
    words.push(s_cbranch_scc0(9)); // jump to else (+9 dwords)
    // then (+9 dwords):
    words.extend(v_writelane(5, 0, 6)); // spill lo -> lane 2
    words.extend(v_writelane(5, 4, 7)); // spill hi (0) -> lane 3
    words.extend(s_mov_lit(9, 0xAAAA_1111));
    words.extend(v_writelane(5, 9, 8)); // spill data -> lane 5
    words.push(s_branch(8)); // jump to merge (+8 dwords)
    // else (+8 dwords):
    words.extend(v_writelane(5, 0, 6)); // spill lo -> lane 2
    words.extend(v_writelane(5, 4, 7)); // spill hi (0) -> lane 3
    words.extend(s_mov_lit(9, 0xBBBB_2222));
    words.extend(v_writelane(5, 9, 8)); // spill data -> lane 5
    // merge: reload pair and consume via s_load_dwordx8
    words.extend(v_readlane(10, 5, 6));
    words.extend(v_readlane(11, 5, 7));
    words.extend(s_load(0x03, 12, 10, 0));
    words.extend(v_readlane(22, 5, 8));
    words.push(v_mov_b32(0, 128));
    words.push(v_mov_b32(1, 12));
    words.extend(global_store_dword(0, 1, 20, 0));
    words.push(v_mov_b32(1, 22));
    words.extend(global_store_dword(0, 1, 20, 4));
    words.push(S_ENDPGM);

    let code: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let program = ir::build(&code, false, 1).expect("build synthetic IR");
    let has_inst = |name: &str| {
        program
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|inst| inst.name() == name)
    };
    assert!(
        has_inst("v_writelane_b32"),
        "expected v_writelane_b32 in IR"
    );
    assert!(has_inst("v_readlane_b32"), "expected v_readlane_b32 in IR");
    assert!(has_inst("s_load_dwordx8"), "expected s_load_dwordx8 in IR");

    let root_block = RootBlock::layout(
        &[
            RootShape::Table(1),
            RootShape::Constants(2),
            RootShape::Table(1),
        ],
        false,
    )
    .expect("root layout");
    let bindings = [
        (0u8, SgprBinding::TablePtr32 { field: 0, range: 0 }),
        (1u8, SgprBinding::Constant { field: 1, dword: 0 }),
        (2u8, SgprBinding::Constant { field: 1, dword: 1 }),
        (20u8, SgprBinding::TableLo { field: 2, range: 0 }),
        (21u8, SgprBinding::TableHi { field: 2, range: 0 }),
    ];
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute_root_with(
        &program,
        &io,
        &root_block,
        &bindings,
        [32, 1, 1],
        0,
        EmitOptions::default(),
    )
    .expect("expected spilled TablePtr32 pair with constant high word to emit");
    assert_eq!(module.words[0], crate::shader::SPIRV_MAGIC);
    validate_spirv_if_available(&module.words);
}

#[test]
fn gantry_25046a9_s_not_b32_mask_read_emits_and_validates() {
    let sop1 = |op: u32, sdst: u32, src0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | src0;
    let sop2 = |op: u32, sdst: u32, src0: u32, src1: u32| {
        0x8000_0000 | (op << 23) | (sdst << 16) | (src1 << 8) | src0
    };
    let vop3 = |op: u32, vdst: u32, src0: u32, src1: u32| -> [u32; 2] {
        [0xD400_0000 | (op << 16) | vdst, (src1 << 9) | src0]
    };
    let v_mov_b32 = |vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (0x01 << 9) | src0;
    let global_store_dword = |vaddr: u32, vdata: u32, saddr: u32, off: u32| -> [u32; 2] {
        [
            0xDC70_8000 | (off & 0x0FFF),
            (saddr << 16) | (vdata << 8) | vaddr,
        ]
    };
    const VCC_LO: u32 = 106;
    const S_ENDPGM: u32 = 0xBF81_0000;

    // Synthetic wave32 compute shader: v_cmp_eq_u32 writes vcc_lo, s_not_b32
    // complements it as a Ty::U32 value, and s_and_b32 consumes the result as u32.
    // Fails on gantry b13e15e ("raw mask read") and passes on 25046a9 (gfx10-spv #87 / #89).
    let mut words = Vec::new();
    words.extend(vop3(0xC2, VCC_LO, 256, 0)); // v_cmp_eq_u32 vcc, v0, s0
    words.push(sop1(0x07, 4, VCC_LO)); // s_not_b32 s4, vcc_lo (Ty::U32)
    words.push(sop2(0x0E, 5, 4, 1)); // s_and_b32 s5, s4, s1
    words.push(v_mov_b32(0, 128)); // v0 = 0
    words.push(v_mov_b32(1, 4)); // v1 = s4
    words.extend(global_store_dword(0, 1, 2, 0));
    words.push(v_mov_b32(1, 5)); // v1 = s5
    words.extend(global_store_dword(0, 1, 2, 4));
    words.push(S_ENDPGM);

    let code: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let program = ir::build(&code, false, 1).expect("build synthetic IR");
    let has_inst = |name: &str| {
        program
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|inst| inst.name() == name)
    };
    assert!(has_inst("v_cmp_eq_u32"), "expected v_cmp_eq_u32 in IR");
    assert!(has_inst("s_not_b32"), "expected s_not_b32 in IR");
    assert!(has_inst("s_and_b32"), "expected s_and_b32 in IR");

    let root_block = RootBlock::layout(&[RootShape::Constants(4)], false).expect("root layout");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
        (2u8, SgprBinding::Constant { field: 0, dword: 2 }),
        (3u8, SgprBinding::Constant { field: 0, dword: 3 }),
    ];
    let mut inputs = Vec::new();
    if let Some(&(_, tid)) = program.inputs.iter().find(|(reg, _)| *reg == Reg::V(0)) {
        inputs.push((tid, Input::ThreadIdInGroup(0)));
    }
    let io = Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute_root_with(
        &program,
        &io,
        &root_block,
        &bindings,
        [32, 1, 1],
        0,
        EmitOptions::default(),
    )
    .expect("expected s_not_b32 reading wave-mask vcc_lo as u32 to emit");
    assert_eq!(module.words[0], crate::shader::SPIRV_MAGIC);
    validate_spirv_if_available(&module.words);
}

#[test]
fn gantry_25046a9_outer_selection_x_with_in_loop_unreachable_multi_exit_emits_and_validates() {
    let s_mov_imm = |sdst: u32, imm: u32| 0xBE80_0300 | (sdst << 16) | (128 + imm);
    let s_add_u32 =
        |sdst: u32, ssrc0: u32, ssrc1: u32| 0x8000_0000 | (sdst << 16) | (ssrc1 << 8) | ssrc0;
    let s_add_u32_imm =
        |sdst: u32, ssrc0: u32, imm: u32| 0x8000_0000 | (sdst << 16) | ((128 + imm) << 8) | ssrc0;
    let s_cmp_eq_imm = |ssrc0: u32, imm: u32| 0xBF00_0000 | ((128 + imm) << 8) | ssrc0;
    let s_branch = |simm16: i16| 0xBF82_0000 | (simm16 as u16 as u32);
    let s_cbranch_scc1 = |simm16: i16| 0xBF85_0000 | (simm16 as u16 as u32);
    let v_mov_b32 = |vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (0x01 << 9) | src0;
    let global_store_dword = |vaddr: u32, vdata: u32, saddr: u32| -> [u32; 2] {
        [0xDC70_8000, (saddr << 16) | (vdata << 8) | vaddr]
    };
    const OP_UNREACHABLE: u32 = 255;
    const S_ENDPGM: u32 = 0xBF81_0000;

    // Synthetic wave32 compute shader with an outer early-return guard chain
    // (b0 -> exit, b1; b1 -> exit, b2; b2 -> exit, b3) requiring a synthetic
    // selection_x around a synthetic multi-exit outer loop containing an
    // in-loop all-exit multi-exit inner loop (to_unreachable dispatch_x).
    // Fails on gantry b13e15e ("selection merge does not nest") and passes on
    // 25046a9 (gfx10-spv #88 / #90).
    let mut words = vec![
        s_mov_imm(5, 0),         //  0: b0: s5 = 0
        s_cmp_eq_imm(0, 1),      //  1: if s0 == 1 goto exit (42)
        s_cbranch_scc1(39),      //  2: -> exit (42)
        s_mov_imm(5, 2),         //  3: b1: s5 = 2
        s_cmp_eq_imm(0, 2),      //  4: if s0 == 2 goto exit (42)
        s_cbranch_scc1(36),      //  5: -> exit (42)
        s_mov_imm(5, 5),         //  6: b2: s5 = 5
        s_cmp_eq_imm(0, 3),      //  7: if s0 == 3 goto exit (42)
        s_cbranch_scc1(33),      //  8: -> exit (42)
        s_mov_imm(4, 0),         //  9: b3: s4 = 0 (outer counter)
        s_mov_imm(7, 7),         // 10: s7 = 7 (live value updated in inner body)
        s_add_u32_imm(4, 4, 1),  // 11: OH: s4 += 1
        s_cmp_eq_imm(4, 4),      // 12: if s4 == 4 goto E0 (32)
        s_cbranch_scc1(18),      // 13: -> E0 (32)
        s_mov_imm(6, 0),         // 14: s6 = 0 (inner counter)
        s_add_u32_imm(6, 6, 1),  // 15: IH: s6 += 1
        s_cmp_eq_imm(6, 3),      // 16: if s6 == 3 goto ArmB (22)
        s_cbranch_scc1(4),       // 17: -> ArmB (22)
        s_add_u32(7, 7, 4),      // 18: IL: s7 += s4
        s_cmp_eq_imm(0, 0),      // 19: if s0 == 0 goto ArmA (27)
        s_cbranch_scc1(6),       // 20: -> ArmA (27)
        s_branch(-7),            // 21: -> IH (15)
        s_add_u32(5, 5, 7),      // 22: ArmB: s5 += s7
        s_add_u32_imm(5, 5, 11), // 23: s5 += 11
        s_cmp_eq_imm(1, 0),      // 24: if s1 == 0 goto E2 (37)
        s_cbranch_scc1(11),      // 25: -> E2 (37)
        s_branch(-16),           // 26: -> OH (11)
        s_add_u32(5, 5, 7),      // 27: ArmA: s5 += s7
        s_add_u32_imm(5, 5, 23), // 28: s5 += 23
        s_cmp_eq_imm(1, 1),      // 29: if s1 == 1 goto E1 (34)
        s_cbranch_scc1(3),       // 30: -> E1 (34)
        s_branch(-21),           // 31: -> OH (11)
        s_add_u32_imm(5, 5, 41), // 32: E0: s5 += 41
        s_branch(6),             // 33: -> J (40)
        s_add_u32(5, 5, 7),      // 34: E1: s5 += s7
        s_add_u32_imm(5, 5, 53), // 35: s5 += 53
        s_branch(3),             // 36: -> J (40)
        s_add_u32(5, 5, 7),      // 37: E2: s5 += s7
        s_add_u32_imm(5, 5, 61), // 38: s5 += 61
        s_branch(0),             // 39: -> J (40)
        s_add_u32_imm(5, 5, 9),  // 40: J: s5 += 9
        s_branch(0),             // 41: -> exit (42)
        v_mov_b32(0, 128),       // 42: exit: v0 = 0
        v_mov_b32(1, 5),         // 43: v1 = s5
    ];
    words.extend(global_store_dword(0, 1, 2)); // 44..46: store to s[2:3]
    words.push(S_ENDPGM); // 46

    let code: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let program = ir::build(&code, false, 0).expect("build synthetic IR");
    let root_block = RootBlock::layout(&[RootShape::Constants(4)], false).expect("root layout");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
        (2u8, SgprBinding::Constant { field: 0, dword: 2 }),
        (3u8, SgprBinding::Constant { field: 0, dword: 3 }),
    ];
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute_root_with(
        &program,
        &io,
        &root_block,
        &bindings,
        [1, 1, 1],
        0,
        EmitOptions::default(),
    )
    .expect("expected outer selection_x with in-loop unreachable multi-exit loop to emit");
    assert_eq!(module.words[0], crate::shader::SPIRV_MAGIC);
    assert!(
        spirv_has_opcode(&module.words, OP_UNREACHABLE),
        "expected OpUnreachable for synthetic in-loop multi-exit dispatch merge"
    );
    validate_spirv_if_available(&module.words);
}

#[test]
fn gantry_db91f4b_v_mov_b32_mask_dword_read_emits_and_validates() {
    let sop1 = |op: u32, sdst: u32, src0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | src0;
    let vop3 = |op: u32, vdst: u32, src0: u32, src1: u32| -> [u32; 2] {
        [0xD400_0000 | (op << 16) | vdst, (src1 << 9) | src0]
    };
    let v_mov_b32 = |vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (0x01 << 9) | src0;
    let global_store_dword = |vaddr: u32, vdata: u32, saddr: u32, off: u32| -> [u32; 2] {
        [
            0xDC70_8000 | (off & 0x0FFF),
            (saddr << 16) | (vdata << 8) | vaddr,
        ]
    };
    const EXEC_LO: u32 = 126;
    const OP_CAPABILITY: u32 = 17;
    const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
    const S_ENDPGM: u32 = 0xBF81_0000;

    // Synthetic wave32 compute shader: v_cmp_eq_u32 writes a mask SGPR (s4),
    // and plain v_mov_b32 reads s4 into VGPRs under both full EXEC and narrowed
    // EXEC (via v_cmpx_lt_u32), then stores both results.
    // Fails on gantry 25046a9 ("raw mask read") and passes on db91f4b (gfx10-spv #93).
    let mut words = Vec::new();
    words.extend(vop3(0xC2, 4, 256, 0)); // v_cmp_eq_u32 s4, v0, s0
    words.push(v_mov_b32(1, 4)); // v_mov_b32 v1, s4 (full EXEC)
    words.push(v_mov_b32(2, 128 + 55)); // v_mov_b32 v2, 55 (inactive-lane sentinel)
    words.push(sop1(0x03, 10, EXEC_LO)); // s_mov_b32 s10, exec_lo
    words.extend(vop3(0xD1, 0, 256, 1)); // v_cmpx_lt_u32 v0, s1 (narrow EXEC)
    words.push(v_mov_b32(2, 4)); // v_mov_b32 v2, s4 (narrowed EXEC)
    words.push(sop1(0x03, EXEC_LO, 10)); // s_mov_b32 exec_lo, s10 (restore EXEC)
    words.push(v_mov_b32(3, 128)); // v3 = 0
    words.extend(global_store_dword(3, 1, 2, 0));
    words.extend(global_store_dword(3, 2, 2, 4));
    words.push(S_ENDPGM);

    let code: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let program = ir::build(&code, false, 1).expect("build synthetic IR");
    let has_inst = |name: &str| {
        program
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|inst| inst.name() == name)
    };
    assert!(has_inst("v_cmp_eq_u32"), "expected v_cmp_eq_u32 in IR");
    assert!(has_inst("v_cmpx_lt_u32"), "expected v_cmpx_lt_u32 in IR");
    assert!(has_inst("v_mov_b32"), "expected v_mov_b32 in IR");

    let root_block = RootBlock::layout(&[RootShape::Constants(4)], false).expect("root layout");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
        (2u8, SgprBinding::Constant { field: 0, dword: 2 }),
        (3u8, SgprBinding::Constant { field: 0, dword: 3 }),
    ];
    let mut inputs = Vec::new();
    if let Some(&(_, tid)) = program.inputs.iter().find(|(reg, _)| *reg == Reg::V(0)) {
        inputs.push((tid, Input::ThreadIdInGroup(0)));
    }
    let io = Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute_root_with(
        &program,
        &io,
        &root_block,
        &bindings,
        [32, 1, 1],
        0,
        EmitOptions::default(),
    )
    .expect("expected plain v_mov_b32 reading wave-mask SGPR to emit");
    assert_eq!(module.words[0], crate::shader::SPIRV_MAGIC);
    let has_ballot_cap = {
        let mut found = false;
        let mut i = 5usize;
        while i < module.words.len() {
            let wc = (module.words[i] >> 16) as usize;
            let op = module.words[i] & 0xFFFF;
            if wc == 0 || i + wc > module.words.len() {
                break;
            }
            if op == OP_CAPABILITY && wc >= 2 && module.words[i + 1] == CAP_GROUP_NON_UNIFORM_BALLOT
            {
                found = true;
                break;
            }
            i += wc;
        }
        found
    };
    assert!(
        has_ballot_cap,
        "expected OpCapability GroupNonUniformBallot for v_mov_b32 mask-dword read"
    );
    validate_spirv_if_available(&module.words);
}

#[test]
fn gantry_db91f4b_in_loop_ladder_unreachable_multi_exit_inner_loop_emits_and_validates() {
    let s_mov_imm = |sdst: u32, imm: u32| 0xBE80_0300 | (sdst << 16) | (128 + imm);
    let s_add_u32 =
        |sdst: u32, ssrc0: u32, ssrc1: u32| 0x8000_0000 | (sdst << 16) | (ssrc1 << 8) | ssrc0;
    let s_add_u32_imm =
        |sdst: u32, ssrc0: u32, imm: u32| 0x8000_0000 | (sdst << 16) | ((128 + imm) << 8) | ssrc0;
    let s_cmp_eq_imm = |ssrc0: u32, imm: u32| 0xBF00_0000 | ((128 + imm) << 8) | ssrc0;
    let s_branch = |simm16: i16| 0xBF82_0000 | (simm16 as u16 as u32);
    let s_cbranch_scc1 = |simm16: i16| 0xBF85_0000 | (simm16 as u16 as u32);
    let v_mov_b32 = |vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (0x01 << 9) | src0;
    let global_store_dword = |vaddr: u32, vdata: u32, saddr: u32| -> [u32; 2] {
        [0xDC70_8000, (saddr << 16) | (vdata << 8) | vaddr]
    };
    const OP_UNREACHABLE: u32 = 255;
    const S_ENDPGM: u32 = 0xBF81_0000;

    // Synthetic wave32 compute shader with an enclosing loop containing a
    // selection ladder (OH -> {ArmA, ArmB} -> {InnerLoop, Bypass}) whose arm
    // enters a to_unreachable multi-exit inner loop (LadderStep::Loop) exiting
    // directly to the enclosing loop's continue (OH) and merge (OuterExit1/2)
    // targets. Fails on gantry 25046a9 and passes on db91f4b (gfx10-spv #94).
    let mut words = vec![
        s_mov_imm(4, 0),         //  0: s4 = 0 (outer counter)
        s_mov_imm(5, 0),         //  1: s5 = 0 (accumulator)
        s_mov_imm(7, 1),         //  2: s7 = 1 (state carried across loop)
        s_add_u32_imm(4, 4, 1),  //  3: OH: s4 += 1
        s_cmp_eq_imm(0, 0),      //  4: if s0 == 0 goto ArmA (10); else ArmB (6)
        s_cbranch_scc1(4),       //  5: -> ArmA (10)
        s_add_u32_imm(7, 7, 3),  //  6: ArmB: s7 += 3
        s_cmp_eq_imm(1, 0),      //  7: if s1 == 0 goto InnerLoop (14); else Bypass (32)
        s_cbranch_scc1(5),       //  8: -> InnerLoop (14)
        s_branch(22),            //  9: -> Bypass (32)
        s_add_u32_imm(7, 7, 1),  // 10: ArmA: s7 += 1
        s_cmp_eq_imm(1, 0),      // 11: if s1 == 0 goto InnerLoop (14); else Bypass (32)
        s_cbranch_scc1(1),       // 12: -> InnerLoop (14)
        s_branch(18),            // 13: -> Bypass (32)
        s_mov_imm(6, 0),         // 14: InnerLoop: s6 = 0
        s_add_u32_imm(6, 6, 1),  // 15: IH: s6 += 1
        s_cmp_eq_imm(6, 2),      // 16: if s6 == 2 goto InnerExitB (22)
        s_cbranch_scc1(4),       // 17: -> InnerExitB (22)
        s_add_u32(7, 7, 4),      // 18: IL: s7 += s4
        s_cmp_eq_imm(0, 0),      // 19: if s0 == 0 goto InnerExitA (27)
        s_cbranch_scc1(6),       // 20: -> InnerExitA (27)
        s_branch(-7),            // 21: -> IH (15)
        s_add_u32(5, 5, 7),      // 22: InnerExitB: s5 += s7
        s_add_u32_imm(5, 5, 7),  // 23: s5 += 7
        s_cmp_eq_imm(4, 2),      // 24: if s4 == 2 goto OuterExit2 (39)
        s_cbranch_scc1(13),      // 25: -> OuterExit2 (39)
        s_branch(-24),           // 26: -> OH (3)
        s_add_u32(5, 5, 7),      // 27: InnerExitA: s5 += s7
        s_add_u32_imm(5, 5, 13), // 28: s5 += 13
        s_cmp_eq_imm(4, 2),      // 29: if s4 == 2 goto OuterExit1 (37)
        s_cbranch_scc1(6),       // 30: -> OuterExit1 (37)
        s_branch(-29),           // 31: -> OH (3)
        s_add_u32(5, 5, 7),      // 32: Bypass: s5 += s7
        s_add_u32_imm(5, 5, 19), // 33: s5 += 19
        s_cmp_eq_imm(4, 2),      // 34: if s4 == 2 goto OuterExit2 (39)
        s_cbranch_scc1(3),       // 35: -> OuterExit2 (39)
        s_branch(-34),           // 36: -> OH (3)
        s_add_u32_imm(5, 5, 29), // 37: OuterExit1: s5 += 29
        s_branch(2),             // 38: -> Join (41)
        s_add_u32_imm(5, 5, 31), // 39: OuterExit2: s5 += 31
        s_branch(0),             // 40: -> Join (41)
        v_mov_b32(0, 128),       // 41: Join: v0 = 0
        v_mov_b32(1, 5),         // 42: v1 = s5
    ];
    words.extend(global_store_dword(0, 1, 2)); // 43..45: store to s[2:3]
    words.push(S_ENDPGM); // 45

    let code: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let program = ir::build(&code, false, 0).expect("build synthetic IR");
    let root_block = RootBlock::layout(&[RootShape::Constants(4)], false).expect("root layout");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
        (2u8, SgprBinding::Constant { field: 0, dword: 2 }),
        (3u8, SgprBinding::Constant { field: 0, dword: 3 }),
    ];
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute_root_with(
        &program,
        &io,
        &root_block,
        &bindings,
        [1, 1, 1],
        0,
        EmitOptions::default(),
    )
    .expect("expected in-loop ladder with unreachable multi-exit inner loop to emit");
    assert_eq!(module.words[0], crate::shader::SPIRV_MAGIC);
    assert!(
        spirv_has_opcode(&module.words, OP_UNREACHABLE),
        "expected OpUnreachable for synthetic in-loop multi-exit dispatch merge"
    );
    validate_spirv_if_available(&module.words);
}

#[test]
fn gantry_9f08c66_valu_bitwise_mask_read_translates_and_mod_fails_closed() {
    let sop1 = |op: u32, sdst: u32, src0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | src0;
    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    let vop3 = |op: u32, vdst: u32, src0: u32, src1: u32, src2: u32| -> [u32; 2] {
        [
            0xD400_0000 | (op << 16) | vdst,
            (src2 << 18) | (src1 << 9) | src0,
        ]
    };
    let v_mov_b32 = |vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (0x01 << 9) | src0;
    let global_store_dword = |vaddr: u32, vdata: u32, saddr: u32, off: u32| -> [u32; 2] {
        [
            0xDC70_8000 | (off & 0x0FFF),
            (saddr << 16) | (vdata << 8) | vaddr,
        ]
    };
    const VCC_LO: u32 = 106;
    const EXEC_LO: u32 = 126;
    const OP_CAPABILITY: u32 = 17;
    const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
    const S_ENDPGM: u32 = 0xBF81_0000;

    let emit_from_words = |words: &[u32]| {
        let code: Vec<u8> = words.iter().copied().flat_map(u32::to_le_bytes).collect();
        let program = ir::build(&code, false, 1).expect("build synthetic IR");
        let root_block = RootBlock::layout(&[RootShape::Constants(4)], false).expect("root layout");
        let bindings = [
            (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
            (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
            (2u8, SgprBinding::Constant { field: 0, dword: 2 }),
            (3u8, SgprBinding::Constant { field: 0, dword: 3 }),
        ];
        let mut inputs = Vec::new();
        if let Some(&(_, tid)) = program.inputs.iter().find(|(reg, _)| *reg == Reg::V(0)) {
            inputs.push((tid, Input::ThreadIdInGroup(0)));
        }
        let io = Io {
            inputs,
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        let res = emit_compute_root_with(
            &program,
            &io,
            &root_block,
            &bindings,
            [32, 1, 1],
            0,
            EmitOptions::default(),
        );
        (program, res)
    };

    // 1. Positive: plain unmodified v_or3_b32 reading vcc_lo and exec_lo under
    //    both full EXEC and narrowed EXEC translates and validates with spirv-val.
    //    Fails on gantry db91f4b ("raw mask read") and passes on 9f08c66 (gantry#117).
    let mut plain_words = Vec::new();
    plain_words.push(v_mov_b32(1, 128 + 7)); // v1 = 7
    plain_words.push(v_mov_b32(2, 128 + 55)); // v2 = 55 (inactive-lane sentinel)
    plain_words.extend(vop3(0xC2, VCC_LO, 256, 0, 0)); // v_cmp_eq_u32 vcc_lo, v0, s0
    plain_words.extend(vop3(0x372, 1, VCC_LO, EXEC_LO, 257)); // v_or3_b32 v1, vcc_lo, exec_lo, v1
    plain_words.push(sop1(0x03, 10, EXEC_LO)); // s_mov_b32 s10, exec_lo
    plain_words.extend(vop3(0xD1, 0, 256, 1, 0)); // v_cmpx_lt_u32 v0, s1 (narrow EXEC)
    plain_words.extend(vop3(0x372, 2, VCC_LO, EXEC_LO, 258)); // v_or3_b32 v2, vcc_lo, exec_lo, v2
    plain_words.push(sop1(0x03, EXEC_LO, 10)); // s_mov_b32 exec_lo, s10 (restore EXEC)
    plain_words.push(v_mov_b32(3, 128)); // v3 = 0
    plain_words.extend(global_store_dword(3, 1, 2, 0));
    plain_words.extend(global_store_dword(3, 2, 2, 4));
    plain_words.push(S_ENDPGM);

    let (program, emitted) = emit_from_words(&plain_words);
    assert!(
        program
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|inst| inst.name() == "v_or3_b32"),
        "expected v_or3_b32 in IR"
    );
    let module = emitted.expect("expected plain v_or3_b32 reading vcc_lo/exec_lo to emit");
    assert_eq!(module.words[0], crate::shader::SPIRV_MAGIC);
    let has_ballot_cap = {
        let mut found = false;
        let mut i = 5usize;
        while i < module.words.len() {
            let wc = (module.words[i] >> 16) as usize;
            let op = module.words[i] & 0xFFFF;
            if wc == 0 || i + wc > module.words.len() {
                break;
            }
            if op == OP_CAPABILITY && wc >= 2 && module.words[i + 1] == CAP_GROUP_NON_UNIFORM_BALLOT
            {
                found = true;
                break;
            }
            i += wc;
        }
        found
    };
    assert!(
        has_ballot_cap,
        "expected OpCapability GroupNonUniformBallot for v_or3_b32 mask-dword read"
    );
    validate_spirv_if_available(&module.words);

    // 2. Negative (VOP3 modifier): v_or3_b32 with clamp modifier reading vcc_lo
    //    must still fail closed with "valu modifier".
    let or3_clamp = vop3(0x372, 1, VCC_LO, 257, 128);
    let mut mod_words = vec![v_mov_b32(1, 129)];
    mod_words.extend(vop3(0xC2, VCC_LO, 256, 0, 0)); // v_cmp_eq_u32 vcc_lo, v0, s0
    mod_words.push(or3_clamp[0] | (1 << 15)); // clamp bit
    mod_words.push(or3_clamp[1]);
    mod_words.push(S_ENDPGM);
    let (_, mod_res) = emit_from_words(&mod_words);
    assert!(
        matches!(
            mod_res,
            Err(gfx10_spv::ShaderError::Unsupported {
                what: "valu modifier",
                ..
            })
        ),
        "expected modified v_or3_b32 reading vcc_lo to fail closed with valu modifier, got {mod_res:?}"
    );

    // 3. Negative (SDWA): v_or_b32_sdwa reading exec_lo must still fail closed
    //    with "raw mask read".
    let sdwa_words = [
        v_mov_b32(1, 129),
        vop2(0x1C, 0, 0xF9, 1), // v_or_b32_sdwa v0, exec_lo, v1 src0_sel:BYTE_0 src1_sel:DWORD dst_sel:DWORD
        0x0680_0600 | EXEC_LO,
        S_ENDPGM,
    ];
    let (_, sdwa_res) = emit_from_words(&sdwa_words);
    assert!(
        matches!(
            sdwa_res,
            Err(gfx10_spv::ShaderError::Unsupported {
                what: "raw mask read",
                ..
            })
        ),
        "expected SDWA bitwise op reading exec_lo to fail closed with raw mask read, got {sdwa_res:?}"
    );
}

#[test]
fn gantry_9f08c66_outer_selection_chain_exempts_in_loop_unreachable_multi_exit_ladder_loop() {
    let s_mov_imm = |sdst: u32, imm: u32| 0xBE80_0300 | (sdst << 16) | (128 + imm);
    let s_add_u32 =
        |sdst: u32, ssrc0: u32, ssrc1: u32| 0x8000_0000 | (sdst << 16) | (ssrc1 << 8) | ssrc0;
    let s_add_u32_imm =
        |sdst: u32, ssrc0: u32, imm: u32| 0x8000_0000 | (sdst << 16) | ((128 + imm) << 8) | ssrc0;
    let s_cmp_eq_imm = |ssrc0: u32, imm: u32| 0xBF00_0000 | ((128 + imm) << 8) | ssrc0;
    let s_branch = |simm16: i16| 0xBF82_0000 | (simm16 as u16 as u32);
    let s_cbranch_scc1 = |simm16: i16| 0xBF85_0000 | (simm16 as u16 as u32);
    let v_mov_b32 = |vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (0x01 << 9) | src0;
    let global_store_dword = |vaddr: u32, vdata: u32, saddr: u32| -> [u32; 2] {
        [0xDC70_8000, (saddr << 16) | (vdata << 8) | vaddr]
    };
    const OP_UNREACHABLE: u32 = 255;
    const S_ENDPGM: u32 = 0xBF81_0000;

    // Synthetic wave32 compute shader with an outer early-return guard chain
    // (b0 -> exit, b1; b1 -> exit, b2; b2 -> exit, b3) forming outer
    // selection_x merges enclosing a synthetic multi-exit outer loop (OH),
    // which contains a diamond ladder (H -> {A, B} -> {B_run, B_done}) whose
    // LadderStep::Loop (IH) is a join-less to_unreachable multi-exit inner loop
    // exiting to OH / outer merge.
    // Fails on gantry db91f4b ("selection merge is a ladder step") and passes
    // on 9f08c66 (gantry#118).
    let mut words = vec![
        s_mov_imm(5, 0),         //  0: b0: s5 = 0
        s_cmp_eq_imm(0, 1),      //  1: if s0 == 1 goto exit (68)
        s_cbranch_scc1(65),      //  2: -> exit (68)
        s_add_u32_imm(5, 5, 1),  //  3: b1: s5 = 1
        s_cmp_eq_imm(0, 2),      //  4: if s0 == 2 goto exit (68)
        s_cbranch_scc1(62),      //  5: -> exit (68)
        s_add_u32_imm(5, 5, 2),  //  6: b2: s5 = 3
        s_cmp_eq_imm(0, 3),      //  7: if s0 == 3 goto exit (68)
        s_cbranch_scc1(59),      //  8: -> exit (68)
        s_mov_imm(4, 0),         //  9: b3: s4 = 0 (outer counter)
        s_mov_imm(7, 3),         // 10: s7 = 3 (live state updated in diamond & inner)
        s_mov_imm(8, 0),         // 11: s8 = 0 (diamond -> inner header phi)
        s_add_u32_imm(4, 4, 1),  // 12: OH: s4 += 1
        s_cmp_eq_imm(4, 3),      // 13: if s4 == 3 goto E0 (58)
        s_cbranch_scc1(43),      // 14: -> E0 (58)
        s_cmp_eq_imm(0, 0),      // 15: H: if s0 == 0 goto A (27); else B (17)
        s_cbranch_scc1(10),      // 16: -> A (27)
        s_mov_imm(9, 0),         // 17: B: s9 = 0
        s_add_u32_imm(9, 9, 1),  // 18: OL: s9 += 1
        s_add_u32_imm(7, 7, 1),  // 19: s7 += 1
        s_cmp_eq_imm(9, 2),      // 20: if s9 == 2 goto B_after (23)
        s_cbranch_scc1(1),       // 21: -> B_after (23)
        s_branch(-5),            // 22: -> OL (18)
        s_add_u32_imm(8, 4, 3),  // 23: B_after: s8 = s4 + 3
        s_cmp_eq_imm(1, 0),      // 24: if s1 == 0 goto B_run (37); else B_done (32)
        s_cbranch_scc1(11),      // 25: -> B_run (37)
        s_branch(5),             // 26: -> B_done (32)
        s_add_u32_imm(7, 7, 2),  // 27: A: s7 += 2
        s_add_u32_imm(8, 4, 1),  // 28: s8 = s4 + 1
        s_cmp_eq_imm(1, 0),      // 29: if s1 == 0 goto B_run (37); else B_done (32)
        s_cbranch_scc1(6),       // 30: -> B_run (37)
        s_branch(0),             // 31: -> B_done (32)
        s_add_u32(5, 5, 7),      // 32: B_done: s5 += s7
        s_add_u32_imm(5, 5, 5),  // 33: s5 += 5
        s_cmp_eq_imm(0, 0),      // 34: if s0 == 0 goto E1 (60); else OH (12)
        s_cbranch_scc1(24),      // 35: -> E1 (60)
        s_branch(-25),           // 36: -> OH (12)
        s_mov_imm(6, 0),         // 37: B_run: s6 = 0
        s_add_u32_imm(6, 6, 1),  // 38: IH: s6 += 1
        s_cmp_eq_imm(6, 2),      // 39: if s6 == 2 goto ArmB (46)
        s_cbranch_scc1(5),       // 40: -> ArmB (46)
        s_add_u32(7, 7, 4),      // 41: IL: s7 += s4
        s_add_u32(8, 8, 6),      // 42: s8 += s6
        s_cmp_eq_imm(0, 0),      // 43: if s0 == 0 goto ArmA (52)
        s_cbranch_scc1(7),       // 44: -> ArmA (52)
        s_branch(-8),            // 45: -> IH (38)
        s_add_u32(5, 5, 7),      // 46: ArmB: s5 += s7
        s_add_u32(5, 5, 8),      // 47: s5 += s8
        s_add_u32_imm(5, 5, 10), // 48: s5 += 10
        s_cmp_eq_imm(4, 2),      // 49: if s4 == 2 goto E2 (63)
        s_cbranch_scc1(12),      // 50: -> E2 (63)
        s_branch(-40),           // 51: -> OH (12)
        s_add_u32(5, 5, 7),      // 52: ArmA: s5 += s7
        s_add_u32(5, 5, 8),      // 53: s5 += s8
        s_add_u32_imm(5, 5, 20), // 54: s5 += 20
        s_cmp_eq_imm(4, 2),      // 55: if s4 == 2 goto E1 (60)
        s_cbranch_scc1(3),       // 56: -> E1 (60)
        s_branch(-46),           // 57: -> OH (12)
        s_add_u32_imm(5, 5, 40), // 58: E0: s5 += 40
        s_branch(6),             // 59: -> J (66)
        s_add_u32(5, 5, 7),      // 60: E1: s5 += s7
        s_add_u32_imm(5, 5, 55), // 61: s5 += 55
        s_branch(3),             // 62: -> J (66)
        s_add_u32(5, 5, 7),      // 63: E2: s5 += s7
        s_add_u32_imm(5, 5, 60), // 64: s5 += 60
        s_branch(0),             // 65: -> J (66)
        s_add_u32_imm(5, 5, 5),  // 66: J: s5 += 5
        s_branch(0),             // 67: -> exit (68)
        v_mov_b32(0, 128),       // 68: exit: v0 = 0
        v_mov_b32(1, 5),         // 69: v1 = s5
    ];
    words.extend(global_store_dword(0, 1, 2)); // 70..72: store to s[2:3]
    words.push(S_ENDPGM); // 72

    let code: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let program = ir::build(&code, false, 0).expect("build synthetic IR");
    let root_block = RootBlock::layout(&[RootShape::Constants(4)], false).expect("root layout");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
        (2u8, SgprBinding::Constant { field: 0, dword: 2 }),
        (3u8, SgprBinding::Constant { field: 0, dword: 3 }),
    ];
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute_root_with(
        &program,
        &io,
        &root_block,
        &bindings,
        [1, 1, 1],
        0,
        EmitOptions::default(),
    )
    .expect(
        "expected outer selection_x chain over synthetic multi-exit loop with in-loop unreachable LadderStep::Loop to emit",
    );
    assert_eq!(module.words[0], crate::shader::SPIRV_MAGIC);
    assert!(
        spirv_has_opcode(&module.words, OP_UNREACHABLE),
        "expected OpUnreachable for synthetic in-loop multi-exit dispatch merge"
    );
    validate_spirv_if_available(&module.words);
}

#[test]
fn gantry_99fd1e6_vcc_and_cmp_lg_guarded_pc_rel_readfirstlane_emits_and_validates() {
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| {
        0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    };
    let sopc = |op: u32, ssrc0: u32, ssrc1: u32| 0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0;
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    let vop3 = |op: u32, vdst: u32, sdst: u32, s0: u32, s1: u32, s2: u32| -> [u32; 2] {
        [
            0xD400_0000 | (op << 16) | (sdst << 8) | vdst,
            (s2 << 18) | (s1 << 9) | s0,
        ]
    };
    let s_branch = |simm16: i16| 0xBF82_0000 | (simm16 as u16 as u32);
    let s_cbranch_scc0 = |simm16: i16| 0xBF84_0000 | (simm16 as u16 as u32);
    let s_cbranch_vccz = |simm16: i16| 0xBF86_0000 | (simm16 as u16 as u32);
    let s_cbranch_vccnz = |simm16: i16| 0xBF87_0000 | (simm16 as u16 as u32);
    let s_load_dword = |sdata: u32, sbase: u32, soffset: u32, imm: i32| -> [u32; 2] {
        [
            0xF400_0000 | (sdata << 6) | (sbase >> 1),
            (soffset << 25) | ((imm as u32) & 0x001F_FFFF),
        ]
    };
    let global_store_dword = |vaddr: u32, vdata: u32, saddr: u32| -> [u32; 2] {
        [0xDC70_8000, (saddr << 16) | (vdata << 8) | vaddr]
    };
    const NULL: u32 = gfx10_spv::gfx10::NULL as u32;
    const S_ENDPGM: u32 = 0xBF81_0000;
    const RODATA: [u32; 4] = [0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444];

    #[derive(Clone, Copy)]
    enum Guard {
        Vccz,
        Vccnz,
        CmpLgU32,
    }

    // Synthetic wave32 compute shader exercising PC-relative .rodata address
    // broadcast via v_readfirstlane_b32 under ExecKnownNonZero guards added in
    // gantry 99fd1e6 (gantry#197): s_cbranch_vccz/nz + s_and_saveexec_b32 and
    // wave32 s_cmp_lg_u32. Fails on gantry 64578ae and passes on 99fd1e6.
    let build = |guard: Guard| -> Vec<u8> {
        let mut w = Vec::new();
        w.push(sop1(0x1F, 4, 0)); // s_getpc_b64 s[4:5] (pc+4 = 4)
        let lit = w.len() + 1;
        w.extend([sop2(0x00, 6, 4, 255), 0]); // s_add_u32 s6, s4, literal (&RODATA - 4)
        w.push(sop2(0x04, 7, 5, 0x80)); // s_addc_u32 s7, s5, 0
        w.push(sop1(0x03, 10, 0x80)); // s_mov_b32 s10, 0
        w.push(0x7D86_0082); // v_cmp_le_u32 vcc, 2, v0

        let emit_body = |w: &mut Vec<u32>| {
            w.push(vop2(0x1A, 5, 0x82, 0)); // v_lshlrev_b32 v5, 2, v0
            w.extend(vop3(0x30F, 2, 106, 6, 256 + 5, 0)); // v_add_co_u32 v2, vcc, s6, v5
            w.push(vop1(0x01, 8, 0x80)); // v_mov_b32 v8, 0
            w.push(vop2(0x28, 3, 7, 8)); // v_add_co_ci_u32 v3, vcc, s7, v8
            w.push(vop1(0x02, 12, 256 + 2)); // v_readfirstlane_b32 s12, v2
            w.push(vop1(0x02, 13, 256 + 3)); // v_readfirstlane_b32 s13, v3
            w.extend(s_load_dword(10, 12, NULL, 0)); // s_load_dword s10, s[12:13], null, 0
        };

        match guard {
            Guard::Vccz => {
                let br = w.len();
                w.push(0);
                w.push(sop1(0x3C, 16, 106)); // s_and_saveexec_b32 s16, vcc_lo
                emit_body(&mut w);
                w.push(sop1(0x03, 126, 16)); // s_mov_b32 exec_lo, s16
                let end = w.len();
                w[br] = s_cbranch_vccz((end - br - 1) as i16);
            }
            Guard::Vccnz => {
                let br = w.len();
                w.push(0);
                let skip = w.len();
                w.push(0);
                let body = w.len();
                w.push(sop1(0x3C, 16, 106)); // s_and_saveexec_b32 s16, vcc_lo
                emit_body(&mut w);
                w.push(sop1(0x03, 126, 16)); // s_mov_b32 exec_lo, s16
                let end = w.len();
                w[br] = s_cbranch_vccnz((body - br - 1) as i16);
                w[skip] = s_branch((end - skip - 1) as i16);
            }
            Guard::CmpLgU32 => {
                // Compare a Ty::U32 mask (root constant s2) with s_cmp_lg_u32 s2, 0,
                // guard with s_cbranch_scc0, and load exec_lo from s2 so
                // ExecKnownNonZero proves the PC-relative v_readfirstlane_b32 body
                // executes with nonempty EXEC (emit_stage rejects raw Ty::Bool
                // reads in s_cmp_*_u32).
                w.push(sop1(0x03, 16, 126)); // s_mov_b32 s16, exec_lo
                w.push(sopc(0x07, 2, 0x80)); // s_cmp_lg_u32 s2, 0
                let br = w.len();
                w.push(0);
                w.push(sop1(0x03, 126, 2)); // s_mov_b32 exec_lo, s2
                emit_body(&mut w);
                w.push(sop1(0x03, 126, 16)); // s_mov_b32 exec_lo, s16
                let end = w.len();
                w[br] = s_cbranch_scc0((end - br - 1) as i16);
            }
        }

        w.push(vop1(0x01, 4, 10)); // v_mov_b32 v4, s10
        w.push(vop2(0x1A, 9, 0x82, 0)); // v_lshlrev_b32 v9, 2, v0
        w.extend(global_store_dword(9, 4, 0)); // global_store_dword v9, v4, s[0:1]
        w.push(S_ENDPGM);
        let rodata_byte_off = w.len() * 4;
        w[lit] = (rodata_byte_off - 4) as u32;
        w.extend(RODATA);
        w.into_iter().flat_map(u32::to_le_bytes).collect()
    };

    let root_block = RootBlock::layout(&[RootShape::Constants(3)], false).expect("root layout");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
        (2u8, SgprBinding::Constant { field: 0, dword: 2 }),
    ];

    for (label, guard) in [
        ("vccz", Guard::Vccz),
        ("vccnz", Guard::Vccnz),
        ("cmp_lg_u32", Guard::CmpLgU32),
    ] {
        let code = build(guard);
        let program = ir::build(&code, false, 1).expect("build synthetic IR");
        let mut inputs = Vec::new();
        if let Some(&(_, tid)) = program.inputs.iter().find(|(reg, _)| *reg == Reg::V(0)) {
            inputs.push((tid, Input::ThreadIdInGroup(0)));
        }
        let io = Io {
            inputs,
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        let module = emit_compute_root_with(
            &program,
            &io,
            &root_block,
            &bindings,
            [32, 1, 1],
            0,
            EmitOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{label}: expected emit_compute_root_with to succeed: {e}"));
        assert_eq!(module.words[0], crate::shader::SPIRV_MAGIC);
        validate_spirv_if_available(&module.words);
    }
}

#[test]
fn gantry_99fd1e6_non_pc_smem_base_with_zero_pc_hi_emits_and_validates() {
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    let s_load_dword = |sdata: u32, sbase: u32, soffset: u32, imm: i32| -> [u32; 2] {
        [
            0xF400_0000 | (sdata << 6) | (sbase >> 1),
            (soffset << 25) | ((imm as u32) & 0x001F_FFFF),
        ]
    };
    let global_store_dword = |vaddr: u32, vdata: u32, saddr: u32| -> [u32; 2] {
        [0xDC70_8000, (saddr << 16) | (vdata << 8) | vaddr]
    };
    const NULL: u32 = gfx10_spv::gfx10::NULL as u32;
    const S_ENDPGM: u32 = 0xBF81_0000;

    // Synthetic wave32 compute shader pairing a non-PC / non-Table / non-Heap
    // constant root SGPR low dword with zero PcHi (PcHi { exact_hi: Some(0),
    // vsharp_flags: false }) from s_getpc_b64 as the SMEM base pair.
    // Fails on gantry 64578ae and passes on 99fd1e6 (gantry#197).
    let mut w = Vec::new();
    w.push(sop1(0x1F, 4, 0)); // s_getpc_b64 s[4:5] -> s5 is zero PcHi
    w.push(sop1(0x03, 6, 0)); // s_mov_b32 s6, s0 (non-PC/non-Table/non-Heap low addr)
    w.push(sop1(0x03, 7, 5)); // s_mov_b32 s7, s5 (zero PcHi)
    w.extend(s_load_dword(8, 6, NULL, 0)); // s_load_dword s8, s[6:7], null, 0
    w.push(vop1(0x01, 4, 8)); // v_mov_b32 v4, s8
    w.push(vop2(0x1A, 9, 0x82, 0)); // v_lshlrev_b32 v9, 2, v0
    w.extend(global_store_dword(9, 4, 2)); // global_store_dword v9, v4, s[2:3]
    w.push(S_ENDPGM);

    let code: Vec<u8> = w.into_iter().flat_map(u32::to_le_bytes).collect();
    let program = ir::build(&code, false, 1).expect("build synthetic IR");
    let mut inputs = Vec::new();
    if let Some(&(_, tid)) = program.inputs.iter().find(|(reg, _)| *reg == Reg::V(0)) {
        inputs.push((tid, Input::ThreadIdInGroup(0)));
    }
    let root_block = RootBlock::layout(&[RootShape::Constants(4)], false).expect("root layout");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (2u8, SgprBinding::Constant { field: 0, dword: 2 }),
        (3u8, SgprBinding::Constant { field: 0, dword: 3 }),
    ];
    let io = Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute_root_with(
        &program,
        &io,
        &root_block,
        &bindings,
        [4, 1, 1],
        0,
        EmitOptions::default(),
    )
    .expect("expected non-PC/non-Table/non-Heap SMEM base with zero PcHi to emit");
    assert_eq!(module.words[0], crate::shader::SPIRV_MAGIC);
    validate_spirv_if_available(&module.words);
}

#[test]
fn gantry_c039c00_dominated_exec_readfirstlane_pc_rel() {
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| {
        0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    };
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    let vop3 = |op: u32, vdst: u32, sdst: u32, s0: u32, s1: u32, s2: u32| -> [u32; 2] {
        [
            0xD400_0000 | (op << 16) | (sdst << 8) | vdst,
            (s2 << 18) | (s1 << 9) | s0,
        ]
    };
    let s_load_dword = |sdata: u32, sbase: u32, soffset: u32, imm: i32| -> [u32; 2] {
        [
            0xF400_0000 | (sdata << 6) | (sbase >> 1),
            (soffset << 25) | ((imm as u32) & 0x001F_FFFF),
        ]
    };
    let global_store_dword = |vaddr: u32, vdata: u32, saddr: u32| -> [u32; 2] {
        [0xDC70_8000, (saddr << 16) | (vdata << 8) | vaddr]
    };
    const NULL: u32 = gfx10_spv::gfx10::NULL as u32;
    const S_ENDPGM: u32 = 0xBF81_0000;
    const RODATA: [u32; 4] = [0x1111_2222, 0x3333_4444, 0x5555_6666, 0x7777_8888];

    // Synthetic wave32 compute shader narrowing EXEC with s_and_saveexec_b32
    // (no s_cbranch_execz guard), broadcasting a PC-relative .rodata VGPR
    // address through v_readfirstlane_b32, and keeping every transitive consumer
    // dominated by the same EXEC. Fails on gantry 99fd1e6 and passes on
    // c039c00 (gantry#200).
    let mut w = Vec::new();
    w.push(sop1(0x1F, 4, 0)); // s_getpc_b64 s[4:5] (pc+4 = 4)
    let lit = w.len() + 1;
    w.extend([sop2(0x00, 6, 4, 255), 0]); // s_add_u32 s6, s4, literal (&RODATA - 4)
    w.push(sop2(0x04, 7, 5, 0x80)); // s_addc_u32 s7, s5, 0
    w.push(0x7D86_0002); // v_cmp_le_u32 vcc, s2, v0 (no execz branch)
    w.push(sop1(0x3C, 16, 106)); // s_and_saveexec_b32 s16, vcc_lo
    w.push(vop2(0x1A, 5, 0x82, 0)); // v_lshlrev_b32 v5, 2, v0
    w.extend(vop3(0x30F, 2, 106, 6, 256 + 5, 0)); // v_add_co_u32 v2, vcc, s6, v5
    w.push(vop1(0x01, 8, 0x80)); // v_mov_b32 v8, 0
    w.push(vop2(0x28, 3, 7, 8)); // v_add_co_ci_u32 v3, vcc, s7, v8
    w.push(vop1(0x02, 12, 256 + 2)); // v_readfirstlane_b32 s12, v2 (zero-guarded)
    w.push(vop1(0x02, 13, 256 + 3)); // v_readfirstlane_b32 s13, v3 (zero-guarded)
    w.extend(s_load_dword(10, 12, NULL, 0)); // s_load_dword s10, s[12:13], null, 0
    w.push(vop1(0x01, 4, 10)); // v_mov_b32 v4, s10
    w.push(vop2(0x1A, 9, 0x82, 0)); // v_lshlrev_b32 v9, 2, v0
    w.extend(global_store_dword(9, 4, 0)); // global_store_dword v9, v4, s[0:1]
    w.push(S_ENDPGM);
    let rodata_byte_off = w.len() * 4;
    w[lit] = (rodata_byte_off - 4) as u32;
    w.extend(RODATA);

    let code: Vec<u8> = w.into_iter().flat_map(u32::to_le_bytes).collect();
    let program = ir::build(&code, false, 1).expect("build synthetic IR");
    let mut inputs = Vec::new();
    if let Some(&(_, tid)) = program.inputs.iter().find(|(reg, _)| *reg == Reg::V(0)) {
        inputs.push((tid, Input::ThreadIdInGroup(0)));
    }
    let root_block = RootBlock::layout(&[RootShape::Constants(3)], false).expect("root layout");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
        (2u8, SgprBinding::Constant { field: 0, dword: 2 }),
    ];
    let io = Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute_root_with(
        &program,
        &io,
        &root_block,
        &bindings,
        [32, 1, 1],
        0,
        EmitOptions::default(),
    )
    .expect("expected dominated-EXEC guarded readfirstlane pc_rel to emit");
    assert_eq!(module.words[0], crate::shader::SPIRV_MAGIC);
    validate_spirv_if_available(&module.words);
}

#[test]
fn gantry_c039c00_uninit_entry_sgpr_pc_rel_phi() {
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| {
        0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    };
    let sopc = |op: u32, ssrc0: u32, ssrc1: u32| 0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0;
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    let s_cbranch_scc1 = |simm16: i16| 0xBF85_0000 | (simm16 as u16 as u32);
    let s_load_dword = |sdata: u32, sbase: u32, soffset: u32, imm: i32| -> [u32; 2] {
        [
            0xF400_0000 | (sdata << 6) | (sbase >> 1),
            (soffset << 25) | ((imm as u32) & 0x001F_FFFF),
        ]
    };
    let global_store_dword = |vaddr: u32, vdata: u32, saddr: u32| -> [u32; 2] {
        [0xDC70_8000, (saddr << 16) | (vdata << 8) | vaddr]
    };
    const NULL: u32 = gfx10_spv::gfx10::NULL as u32;
    const S_ENDPGM: u32 = 0xBF81_0000;
    const RODATA: [u32; 4] = [0xAAAA_BBBB, 0xCCCC_DDDD, 0xEEEE_FFFF, 0x1234_5678];

    // Synthetic wave32 compute shader joining an uninitialized entry ordinary
    // SGPR pair (s[20:21], outside initialized_sgprs) with an s_getpc_b64-
    // derived pointer at a scalar PcRel phi feeding s_load_dword. Fails on
    // gantry 99fd1e6 and passes on c039c00 (gantry#200).
    let mut w = Vec::new();
    w.push(sopc(0x06, 2, 0x80)); // s_cmp_eq_u32 s2, 0
    let br = w.len();
    w.push(0); // s_cbranch_scc1 -> join (leaves s[20:21] at uninit entry)
    w.push(sop1(0x1F, 4, 0)); // s_getpc_b64 s[4:5]
    let pc4 = w.len() as u32 * 4;
    let lit = w.len() + 1;
    w.extend([sop2(0x00, 20, 4, 255), 0]); // s_add_u32 s20, s4, literal (&RODATA - pc4)
    w.push(sop2(0x04, 21, 5, 0x80)); // s_addc_u32 s21, s5, 0
    let join = w.len();
    w[br] = s_cbranch_scc1((join - br - 1) as i16);
    w.extend(s_load_dword(10, 20, NULL, 0)); // s_load_dword s10, s[20:21], null, 0
    w.push(vop1(0x01, 4, 10)); // v_mov_b32 v4, s10
    w.push(vop2(0x1A, 9, 0x82, 0)); // v_lshlrev_b32 v9, 2, v0
    w.extend(global_store_dword(9, 4, 0)); // global_store_dword v9, v4, s[0:1]
    w.push(S_ENDPGM);
    let rodata_byte_off = w.len() * 4;
    w[lit] = (rodata_byte_off as u32) - pc4;
    w.extend(RODATA);

    let code: Vec<u8> = w.into_iter().flat_map(u32::to_le_bytes).collect();
    let program = ir::build(&code, false, 1).expect("build synthetic IR");
    let mut inputs = Vec::new();
    if let Some(&(_, tid)) = program.inputs.iter().find(|(reg, _)| *reg == Reg::V(0)) {
        inputs.push((tid, Input::ThreadIdInGroup(0)));
    }
    let root_block = RootBlock::layout(&[RootShape::Constants(3)], false).expect("root layout");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
        (2u8, SgprBinding::Constant { field: 0, dword: 2 }),
    ];

    for (label, init_sgprs) in [("some_16", Some(16)), ("none", None)] {
        let io = Io {
            inputs: inputs.clone(),
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: init_sgprs,
        };
        let module = emit_compute_root_with(
            &program,
            &io,
            &root_block,
            &bindings,
            [32, 1, 1],
            0,
            EmitOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{label}: expected uninit entry SGPR pc_rel phi to emit: {e}"));
        assert_eq!(module.words[0], crate::shader::SPIRV_MAGIC);
        validate_spirv_if_available(&module.words);
    }
}

#[test]
fn gantry_187382c_loop_carried_vgpr_mixed_pc_rel_phi() {
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| {
        0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    };
    let sopc = |op: u32, ssrc0: u32, ssrc1: u32| 0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0;
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    let vop3 = |op: u32, vdst: u32, sdst: u32, s0: u32, s1: u32, s2: u32| -> [u32; 2] {
        [
            0xD400_0000 | (op << 16) | (sdst << 8) | vdst,
            (s2 << 18) | (s1 << 9) | s0,
        ]
    };
    let s_load_dwordx2 = |sdata: u32, sbase: u32, soffset: u32, imm: i32| -> [u32; 2] {
        [
            0xF404_0000 | (sdata << 6) | (sbase >> 1),
            (soffset << 25) | ((imm as u32) & 0x001F_FFFF),
        ]
    };
    let global_store_dwordx2 = |vaddr: u32, vdata: u32, saddr: u32| -> [u32; 2] {
        [0xDC74_8000, (saddr << 16) | (vdata << 8) | vaddr]
    };
    let s_branch = |simm16: i16| 0xBF82_0000 | (simm16 as u16 as u32);
    let s_cbranch_scc1 = |simm16: i16| 0xBF85_0000 | (simm16 as u16 as u32);
    const NULL: u32 = gfx10_spv::gfx10::NULL as u32;
    const S_ENDPGM: u32 = 0xBF81_0000;
    const RODATA: [u32; 6] = [
        0x1000_0001,
        0x1000_0002,
        0x1000_0003,
        0x1000_0004,
        0x1000_0005,
        0x1000_0006,
    ];

    // Synthetic wave32 compute shader (Pattern 1 from gantry#205): narrows
    // EXEC with s_and_saveexec_b32 (no execz guard), loops twice across a
    // scalar if/else whose THEN arm overwrites scratch v[44:45] with a
    // PC-relative .rodata address and promotes via guarded v_readfirstlane_b32,
    // while the ELSE arm derives s[6:7] purely in SGPRs, creating dead
    // loop-carried VGPR mixed pc_rel phis at the merge. Fails on gantry
    // c039c00 and passes on 187382c (gantry#205).
    let mut w = Vec::new();
    w.push(sop1(0x1F, 40, 0)); // s_getpc_b64 s[40:41]
    let pc_base = w.len() as u32 * 4;
    let lit_then = w.len() + 1;
    w.extend([sop2(0x00, 42, 40, 255), 0]); // s_add_u32 s42, s40, (&RODATA - pc_base)
    w.push(sop2(0x04, 43, 41, 0x80)); // s_addc_u32 s43, s41, 0
    let lit_else = w.len() + 1;
    w.extend([sop2(0x00, 44, 40, 255), 0]); // s_add_u32 s44, s40, (&RODATA[2] - pc_base)
    w.push(sop2(0x04, 45, 41, 0x80)); // s_addc_u32 s45, s41, 0
    w.push(sop1(0x03, 20, 0x80)); // s_mov_b32 s20, 0 (loop counter)
    w.push(0x7D86_0002); // v_cmp_le_u32 vcc, s2, v0 (no execz branch)
    w.push(sop1(0x3C, 16, 106)); // s_and_saveexec_b32 s16, vcc_lo
    let loop_hdr = w.len();
    w.push(sopc(0x08, 20, 0x80)); // s_cmp_gt_u32 s20, 0
    let br_else = w.len();
    w.push(0); // s_cbranch_scc1 -> else_arm
    // THEN: compute PC-relative VGPR addr in v[44:45] and guarded readfirstlane
    w.push(vop2(0x1A, 5, 0x82, 0)); // v_lshlrev_b32 v5, 2, v0
    w.extend(vop3(0x30F, 44, 106, 42, 256 + 5, 0)); // v_add_co_u32 v44, vcc, s42, v5
    w.push(vop1(0x01, 8, 0x80)); // v_mov_b32 v8, 0
    w.push(vop2(0x28, 45, 43, 8)); // v_add_co_ci_u32 v45, vcc, s43, v8
    w.push(vop1(0x02, 6, 256 + 44)); // v_readfirstlane_b32 s6, v44
    w.push(vop1(0x02, 7, 256 + 45)); // v_readfirstlane_b32 s7, v45
    let br_merge = w.len();
    w.push(0); // s_branch -> merge
    // ELSE: scalar copy leaving v[44:45] untouched from loop-header phi
    let else_arm = w.len();
    w.push(sop1(0x03, 6, 44)); // s_mov_b32 s6, s44
    w.push(sop1(0x03, 7, 45)); // s_mov_b32 s7, s45
    let merge = w.len();
    w.extend(s_load_dwordx2(46, 6, NULL, 0)); // s_load_dwordx2 s[46:47], s[6:7], null, 0
    w.push(vop1(0x01, 10, 46)); // v_mov_b32 v10, s46
    w.push(vop1(0x01, 11, 47)); // v_mov_b32 v11, s47
    w.push(vop2(0x1A, 9, 0x83, 0)); // v_lshlrev_b32 v9, 3, v0
    w.extend(global_store_dwordx2(9, 10, 0)); // global_store_dwordx2 v9, v[10:11], s[0:1]
    w.push(sop2(0x00, 20, 20, 0x81)); // s_add_u32 s20, s20, 1
    w.push(sopc(0x0A, 20, 0x82)); // s_cmp_lt_u32 s20, 2
    let br_loop = w.len();
    w.push(0); // s_cbranch_scc1 -> loop_hdr
    w.push(S_ENDPGM);

    w[br_else] = s_cbranch_scc1((else_arm as isize - br_else as isize - 1) as i16);
    w[br_merge] = s_branch((merge as isize - br_merge as isize - 1) as i16);
    w[br_loop] = s_cbranch_scc1((loop_hdr as isize - br_loop as isize - 1) as i16);
    let rodata_byte_off = w.len() as u32 * 4;
    w[lit_then] = rodata_byte_off - pc_base;
    w[lit_else] = (rodata_byte_off + 8) - pc_base;
    w.extend(RODATA);

    let code: Vec<u8> = w.into_iter().flat_map(u32::to_le_bytes).collect();
    let program = ir::build(&code, false, 1).expect("build synthetic IR");
    let mut inputs = Vec::new();
    if let Some(&(_, tid)) = program.inputs.iter().find(|(reg, _)| *reg == Reg::V(0)) {
        inputs.push((tid, Input::ThreadIdInGroup(0)));
    }
    let root_block = RootBlock::layout(&[RootShape::Constants(3)], false).expect("root layout");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
        (2u8, SgprBinding::Constant { field: 0, dword: 2 }),
    ];
    let io = Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute_root_with(
        &program,
        &io,
        &root_block,
        &bindings,
        [32, 1, 1],
        0,
        EmitOptions::default(),
    )
    .expect("expected dead loop-carried VGPR mixed pc_rel phi to emit");
    assert_eq!(module.words[0], crate::shader::SPIRV_MAGIC);
    validate_spirv_if_available(&module.words);
}

#[test]
fn gantry_187382c_selection_merge_targeting_loop_header() {
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| {
        0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    };
    let sopc = |op: u32, ssrc0: u32, ssrc1: u32| 0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0;
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    let global_store_dword = |vaddr: u32, vdata: u32, saddr: u32| -> [u32; 2] {
        [0xDC70_8000, (saddr << 16) | (vdata << 8) | vaddr]
    };
    let s_cbranch_scc1 = |simm16: i16| 0xBF85_0000 | (simm16 as u16 as u32);
    const S_ENDPGM: u32 = 0xBF81_0000;

    // Synthetic wave32 compute shader (Case A from gantry#206): selection at B1
    // sits outside loop H and converges at H (Target::Block(H)) via a direct
    // arm and a multi-exit inner loop (B2..B3), while B0 also branches straight
    // to H so B1 does not dominate H. Fails on gantry c039c00 and passes on
    // 187382c (gantry#206).
    let mut w = Vec::new();
    // B0: init counters, optionally jump directly to target loop header H
    w.push(sop1(0x03, 5, 0x80)); // s_mov_b32 s5, 0 (accumulator)
    w.push(sop1(0x03, 4, 0x80)); // s_mov_b32 s4, 0 (inner loop counter)
    w.push(sop1(0x03, 6, 0x80)); // s_mov_b32 s6, 0 (target loop counter)
    w.push(sopc(0x06, 2, 0x80)); // s_cmp_eq_u32 s2, 0
    let br_b0_h = w.len();
    w.push(0); // s_cbranch_scc1 -> target_hdr
    // B1: selection header outside loop H
    w.push(sop2(0x00, 5, 5, 0x8A)); // s_add_u32 s5, s5, 10
    w.push(sopc(0x06, 3, 0x80)); // s_cmp_eq_u32 s3, 0
    let br_b1_h = w.len();
    w.push(0); // s_cbranch_scc1 -> target_hdr (direct arm)
    // B2: inner multi-exit loop header
    let inner_hdr = w.len();
    w.push(sopc(0x06, 3, 0x81)); // s_cmp_eq_u32 s3, 1
    let br_b2_h = w.len();
    w.push(0); // s_cbranch_scc1 -> target_hdr (exit 1)
    // B3: inner loop latch
    w.push(sop2(0x00, 5, 5, 0x83)); // s_add_u32 s5, s5, 3
    w.push(sop2(0x00, 4, 4, 0x81)); // s_add_u32 s4, s4, 1
    w.push(sopc(0x0A, 4, 0x82)); // s_cmp_lt_u32 s4, 2
    let br_b3_inner = w.len();
    w.push(0); // s_cbranch_scc1 -> inner_hdr (fallthrough exits to target_hdr)
    // H: target loop header
    let target_hdr = w.len();
    w.push(sop2(0x00, 5, 5, 0x81)); // s_add_u32 s5, s5, 1
    w.push(sop2(0x00, 6, 6, 0x81)); // s_add_u32 s6, s6, 1
    w.push(sopc(0x0A, 6, 0x82)); // s_cmp_lt_u32 s6, 2
    let br_h_self = w.len();
    w.push(0); // s_cbranch_scc1 -> target_hdr
    // Exit: store accumulator
    w.push(vop1(0x01, 4, 5)); // v_mov_b32 v4, s5
    w.push(vop2(0x1A, 9, 0x82, 0)); // v_lshlrev_b32 v9, 2, v0
    w.extend(global_store_dword(9, 4, 0)); // global_store_dword v9, v4, s[0:1]
    w.push(S_ENDPGM);

    w[br_b0_h] = s_cbranch_scc1((target_hdr as isize - br_b0_h as isize - 1) as i16);
    w[br_b1_h] = s_cbranch_scc1((target_hdr as isize - br_b1_h as isize - 1) as i16);
    w[br_b2_h] = s_cbranch_scc1((target_hdr as isize - br_b2_h as isize - 1) as i16);
    w[br_b3_inner] = s_cbranch_scc1((inner_hdr as isize - br_b3_inner as isize - 1) as i16);
    w[br_h_self] = s_cbranch_scc1((target_hdr as isize - br_h_self as isize - 1) as i16);

    let code: Vec<u8> = w.into_iter().flat_map(u32::to_le_bytes).collect();
    let program = ir::build(&code, false, 1).expect("build synthetic IR");
    let mut inputs = Vec::new();
    if let Some(&(_, tid)) = program.inputs.iter().find(|(reg, _)| *reg == Reg::V(0)) {
        inputs.push((tid, Input::ThreadIdInGroup(0)));
    }
    let root_block = RootBlock::layout(&[RootShape::Constants(4)], false).expect("root layout");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
        (2u8, SgprBinding::Constant { field: 0, dword: 2 }),
        (3u8, SgprBinding::Constant { field: 0, dword: 3 }),
    ];
    let io = Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute_root_with(
        &program,
        &io,
        &root_block,
        &bindings,
        [32, 1, 1],
        0,
        EmitOptions::default(),
    )
    .expect("expected synthetic selection merge targeting loop header to emit");
    assert_eq!(module.words[0], crate::shader::SPIRV_MAGIC);
    validate_spirv_if_available(&module.words);
}

#[test]
fn gantry_187382c_mirrored_latch_irreducible_loop() {
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| {
        0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    };
    let sopc = |op: u32, ssrc0: u32, ssrc1: u32| 0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0;
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    let global_store_dword = |vaddr: u32, vdata: u32, saddr: u32| -> [u32; 2] {
        [0xDC70_8000, (saddr << 16) | (vdata << 8) | vaddr]
    };
    let s_branch = |simm16: i16| 0xBF82_0000 | (simm16 as u16 as u32);
    let s_cbranch_scc1 = |simm16: i16| 0xBF85_0000 | (simm16 as u16 as u32);
    const S_ENDPGM: u32 = 0xBF81_0000;

    // Synthetic wave32 compute shader (gantry#203): two-entry irreducible loop
    // whose smaller cyclic latch ({hdr, latch}) exits to the tail and re-enters
    // the acyclic entry chain (chain_a..chain_c). split_irreducible must clone
    // the acyclic chain instead of the cyclic exit-bearing latch. Fails on
    // gantry c039c00 and passes on 187382c (gantry#203).
    let mut w = Vec::new();
    // b0: init counters; if s2 == 0 -> early_end
    w.push(sop1(0x03, 5, 0x80)); // s_mov_b32 s5, 0
    w.push(sop1(0x03, 7, 0x80)); // s_mov_b32 s7, 0
    w.push(sopc(0x06, 2, 0x80)); // s_cmp_eq_u32 s2, 0
    let br_early_end = w.len();
    w.push(0); // s_cbranch_scc1 -> early_end
    // b1: if s2 == 1 -> exit_join
    w.push(sop2(0x00, 5, 5, 0x81)); // s_add_u32 s5, s5, 1
    w.push(sopc(0x06, 2, 0x81)); // s_cmp_eq_u32 s2, 1
    let br_b1_exit = w.len();
    w.push(0); // s_cbranch_scc1 -> exit_join
    // b2: if s2 == 2 -> chain_a (entry 1)
    w.push(sopc(0x06, 2, 0x82)); // s_cmp_eq_u32 s2, 2
    let br_b2_chain = w.len();
    w.push(0); // s_cbranch_scc1 -> chain_a
    // b3: jump to hdr (entry 2)
    w.push(sop2(0x00, 5, 5, 0x84)); // s_add_u32 s5, s5, 4
    let br_b3_hdr = w.len();
    w.push(0); // s_branch -> hdr
    // latch: s7 += 1, s5 += 10; if s7 == 1 -> hdr; else -> chain_a
    let latch = w.len();
    w.push(sop2(0x00, 7, 7, 0x81)); // s_add_u32 s7, s7, 1
    w.push(sop2(0x00, 5, 5, 0x8A)); // s_add_u32 s5, s5, 10
    w.push(sopc(0x06, 7, 0x81)); // s_cmp_eq_u32 s7, 1
    let br_latch_hdr = w.len();
    w.push(0); // s_cbranch_scc1 -> hdr
    // fallthrough into chain_a
    let chain_a = w.len();
    w.push(sop2(0x00, 5, 5, 0x82)); // s_add_u32 s5, s5, 2
    let br_a_b = w.len();
    w.push(0); // s_branch -> chain_b
    let chain_b = w.len();
    w.push(sop2(0x00, 5, 5, 0x85)); // s_add_u32 s5, s5, 5
    let br_b_c = w.len();
    w.push(0); // s_branch -> chain_c
    let chain_c = w.len();
    w.push(sop2(0x00, 5, 5, 0x87)); // s_add_u32 s5, s5, 7
    // fallthrough into hdr
    let hdr = w.len();
    w.push(sopc(0x0A, 7, 3)); // s_cmp_lt_u32 s7, s3
    let br_hdr_latch = w.len();
    w.push(0); // s_cbranch_scc1 -> latch
    // exit_join
    let exit_join = w.len();
    w.push(vop1(0x01, 4, 5)); // v_mov_b32 v4, s5
    w.push(vop2(0x1A, 9, 0x82, 0)); // v_lshlrev_b32 v9, 2, v0
    w.extend(global_store_dword(9, 4, 0)); // global_store_dword v9, v4, s[0:1]
    let early_end = w.len();
    w.push(S_ENDPGM);

    w[br_early_end] = s_cbranch_scc1((early_end as isize - br_early_end as isize - 1) as i16);
    w[br_b1_exit] = s_cbranch_scc1((exit_join as isize - br_b1_exit as isize - 1) as i16);
    w[br_b2_chain] = s_cbranch_scc1((chain_a as isize - br_b2_chain as isize - 1) as i16);
    w[br_b3_hdr] = s_branch((hdr as isize - br_b3_hdr as isize - 1) as i16);
    w[br_latch_hdr] = s_cbranch_scc1((hdr as isize - br_latch_hdr as isize - 1) as i16);
    w[br_a_b] = s_branch((chain_b as isize - br_a_b as isize - 1) as i16);
    w[br_b_c] = s_branch((chain_c as isize - br_b_c as isize - 1) as i16);
    w[br_hdr_latch] = s_cbranch_scc1((latch as isize - br_hdr_latch as isize - 1) as i16);

    let code: Vec<u8> = w.into_iter().flat_map(u32::to_le_bytes).collect();
    let program = ir::build(&code, false, 1).expect("build synthetic IR");
    let mut inputs = Vec::new();
    if let Some(&(_, tid)) = program.inputs.iter().find(|(reg, _)| *reg == Reg::V(0)) {
        inputs.push((tid, Input::ThreadIdInGroup(0)));
    }
    let root_block = RootBlock::layout(&[RootShape::Constants(4)], false).expect("root layout");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
        (2u8, SgprBinding::Constant { field: 0, dword: 2 }),
        (3u8, SgprBinding::Constant { field: 0, dword: 3 }),
    ];
    let io = Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute_root_with(
        &program,
        &io,
        &root_block,
        &bindings,
        [32, 1, 1],
        0,
        EmitOptions::default(),
    )
    .expect("expected mirrored-latch irreducible loop to emit");
    assert_eq!(module.words[0], crate::shader::SPIRV_MAGIC);
    validate_spirv_if_available(&module.words);
}

// SPIR-V decorations (`OpDecorate`).
const DEC_BUILTIN: u32 = 11;
const DEC_NO_PERSPECTIVE: u32 = 13;
const DEC_CENTROID: u32 = 16;
const DEC_SAMPLE: u32 = 17;

fn spirv_decorations(words: &[u32], decoration: u32) -> Vec<Vec<u32>> {
    let mut found = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        if words[i] & 0xFFFF == 71 && wc >= 3 && words[i + 2] == decoration {
            found.push(words[i + 3..i + wc].to_vec());
        }
        i += wc.max(1);
    }
    found
}

/// A pixel shader of `body`, then `exp mrt0` of `colour`.
fn ps_with_ena(
    ena: Option<u32>,
    body: &[u32],
    colour: [u32; 4],
) -> Result<Vec<u32>, ShaderBridgeError> {
    let mut isa = body.to_vec();
    isa.extend_from_slice(&enc_exp(0, 0xF, false, true, colour));
    isa.push(S_ENDPGM);
    isa.push(S_CODE_END);
    let (dxbc, dxil) = build_synthetic_nobc_dxbc_with_ps_ena(
        ShaderStage::Fragment,
        &isa,
        &[("TEXCOORD", 0, 3, 0, 0xF, 0xF)],
        &[("SV_Target", 0, 3, 0, 0xF, 0xF)],
        ena,
    );
    let container = crate::dxbc::parse_dxbc_container(&dxbc).expect("parse PS");
    compile_nobc_fssm_to_spirv(&container, &dxil, ShaderStage::Fragment, None)
}

fn interp_pair(dst: u32, i_reg: u32, row: u32) -> [u32; 2] {
    [
        enc_interp_p1_f32(dst, i_reg, row, 0),
        enc_interp_p2_f32(dst, i_reg + 1, row, 0),
    ]
}

const LAYOUT_REFUSAL: &str = "NOBC FSSM fragment barycentric VGPR layout unexpected";

/// `v0` is zeroed in the lanes that fail a test, then interpolation runs in the others, so
/// the operand of `v_interp_p1` is a per-lane mix of the entry value and the constant.
#[test]
fn fragment_reused_barycentric_vgpr_needs_the_stated_input_enables() {
    let body = [
        0x7D88_0084 | (2 << 9), // v_cmp_gt_u32 vcc, 4, v2
        0xBE80_3C6A,            // s_and_saveexec_b32 s0, vcc_lo
        0x7E00_0280,            // v_mov_b32 v0, 0
        0x8A7E_7E00,            // s_andn2_b32 exec_lo, s0, exec_lo
        enc_interp_p1_f32(4, 0, 0, 0),
        enc_interp_p2_f32(4, 1, 0, 0),
    ];
    let spv = ps_with_ena(Some(0x302), &body, [4; 4]).expect("stated layout must compile");
    validate_spirv_if_available(&spv);
    for decoration in [DEC_NO_PERSPECTIVE, DEC_CENTROID, DEC_SAMPLE] {
        assert!(
            spirv_decorations(&spv, decoration).is_empty(),
            "{decoration}"
        );
    }
    assert!(
        matches!(
            ps_with_ena(None, &body, [4; 4]),
            Err(ShaderBridgeError::Unsupported(LAYOUT_REFUSAL))
        ),
        "without the word the operand has no known origin"
    );
}

#[test]
fn fragment_interpolation_follows_each_stated_pair() {
    // Perspective centre at v0, perspective centroid at v2, linear sample at v4.
    let ena = (1 << 1) | (1 << 2) | (1 << 4);
    let mut body = Vec::new();
    // `spirv-val` refuses two decorations of one input, so each pair reads its own row.
    body.extend_from_slice(&interp_pair(8, 4, 2));
    body.extend_from_slice(&interp_pair(6, 0, 0));
    body.extend_from_slice(&interp_pair(7, 2, 1));
    let mut isa = body.clone();
    isa.extend_from_slice(&enc_exp(0, 0xF, false, true, [6, 7, 8, 8]));
    isa.push(S_ENDPGM);
    let (dxbc, dxil) = build_synthetic_nobc_dxbc_with_ps_ena(
        ShaderStage::Fragment,
        &isa,
        &[
            ("TEXCOORD", 0, 3, 0, 0xF, 0xF),
            ("TEXCOORD", 0, 3, 1, 0xF, 0xF),
            ("TEXCOORD", 0, 3, 2, 0xF, 0xF),
        ],
        &[("SV_Target", 0, 3, 0, 0xF, 0xF)],
        Some(ena),
    );
    let container = crate::dxbc::parse_dxbc_container(&dxbc).expect("parse PS");
    let spv = compile_nobc_fssm_to_spirv(&container, &dxil, ShaderStage::Fragment, None)
        .expect("three stated pairs must compile");
    validate_spirv_if_available(&spv);
    assert_eq!(spirv_decorations(&spv, DEC_CENTROID).len(), 1);
    assert_eq!(spirv_decorations(&spv, DEC_SAMPLE).len(), 1);
    assert_eq!(spirv_decorations(&spv, DEC_NO_PERSPECTIVE).len(), 1);
    assert!(matches!(
        ps_with_ena(None, &body, [6, 7, 8, 8]),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM multiple barycentric pairs require SPI_PS_INPUT_ADDR"
        ))
    ));
}

#[test]
fn fragment_stated_layout_refuses_what_it_cannot_place() {
    // `i` and `j` swapped, and a system value used as `i`.
    for body in [
        [enc_interp_p1_f32(4, 1, 0, 0), enc_interp_p2_f32(4, 0, 0, 0)],
        interp_pair(4, 2, 0),
    ] {
        assert!(matches!(
            ps_with_ena(Some(0x302), &body, [4; 4]),
            Err(ShaderBridgeError::Unsupported(LAYOUT_REFUSAL))
        ));
    }
    // Ancillary is loaded at v2 but the translator cannot supply it.
    assert!(matches!(
        ps_with_ena(
            Some((1 << 1) | (1 << 13)),
            &interp_pair(4, 0, 0),
            [4, 2, 4, 4]
        ),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM fragment VGPR input mapping unavailable"
        ))
    ));
    // No interpolation mode, `POS_W` without a perspective mode, a bit above 15.
    for ena in [1 << 8, (1 << 5) | (1 << 11), (1 << 1) | (1 << 16)] {
        assert!(matches!(
            ps_with_ena(Some(ena), &interp_pair(4, 0, 0), [4; 4]),
            Err(ShaderBridgeError::Unsupported(
                "NOBC FSSM fragment SPI_PS_INPUT_ENA invalid"
            ))
        ));
    }
    // A zero word states nothing: the unstated rules apply.
    ps_with_ena(Some(0), &interp_pair(4, 0, 0), [4; 4]).expect("zero word");
}

#[test]
fn fragment_stated_layout_places_system_values_after_every_enabled_input() {
    // Persp centre (v0, v1), pull model (v2..v4), line stipple (v5), x (v6), z (v7),
    // front face (v8).
    let ena = (1 << 1) | (1 << 3) | (1 << 7) | (1 << 8) | (1 << 10) | (1 << 12);
    let spv = ps_with_ena(Some(ena), &[], [6, 7, 8, 8]).expect("x, z and front face");
    validate_spirv_if_available(&spv);
    let builtins: Vec<u32> = spirv_decorations(&spv, DEC_BUILTIN)
        .into_iter()
        .map(|operands| operands[0])
        .collect();
    assert!(builtins.contains(&15), "FragCoord: {builtins:?}");
    assert!(builtins.contains(&17), "FrontFacing: {builtins:?}");
    for unsupplied in [2, 5] {
        assert!(matches!(
            ps_with_ena(Some(ena), &[], [unsupplied; 4]),
            Err(ShaderBridgeError::Unsupported(
                "NOBC FSSM fragment VGPR input mapping unavailable"
            ))
        ));
    }
}

#[test]
fn nobc_fssm_mesh_lane_swizzle_needs_no_lds() {
    let swizzle = [0xD8D4_005C, 0x0200_0001]; // ds_swizzle_b32 v2, v1 offset:92
    let lds_write = [0xD834_0000, 0x0000_0100]; // ds_write_b32 v0, v1
    let psv0 = make_synthetic_psv0_mesh(0, 3, 1, [32, 1, 1]);
    let compile = |extra: &[u32]| {
        let mut isa = minimal_mesh_triangle_isa();
        // Before the first export, after the constants are loaded.
        let at = 7;
        isa.splice(at..at, extra.iter().copied());
        let dxbc = build_synthetic_mesh_nobc_dxbc(&isa, Some(&psv0), &[]);
        let container = crate::dxbc::parse_dxbc_container(&dxbc).expect("parse mesh dxbc");
        let dxil = container.dxil_bytes.expect("dxil chunk");
        compile_nobc_fssm_to_spirv_with_meta(&container, dxil, ShaderStage::Mesh, None)
    };
    let compiled = compile(&swizzle).expect("a lane swizzle touches no LDS");
    validate_spirv_if_available(&compiled.words);
    for extra in [lds_write.to_vec(), [swizzle, lds_write].concat()] {
        assert!(matches!(
            compile(&extra),
            Err(ShaderBridgeError::Malformed(
                "NOBC FSSM mesh uses LDS without PSV0 GroupSharedBytesUsed"
            ))
        ));
    }
}

/// `PRIM_MASK` (`s2`, behind two bound user SGPRs) goes to `m0`, is kept in lane 5 of `v9`,
/// and returns to `m0` for a second interpolation.
#[test]
fn fragment_primitive_mask_parked_in_a_vgpr_lane_needs_no_binding() {
    let two_constants = [[0u32, 0, 2, 0, 0]];
    let compile = |after_copy: &[u32], after_reload: &[u32]| {
        let mut isa = vec![
            0xBE83_0302, // s_mov_b32 s3, s2
            0xBEFC_0303, // s_mov_b32 m0, s3
            enc_interp_p1_f32(4, 0, 0, 0),
            enc_interp_p2_f32(4, 1, 0, 0),
            0xD761_0009,
            0x0001_0A03, // v_writelane_b32 v9, s3, 5
        ];
        isa.extend_from_slice(after_copy);
        isa.extend_from_slice(&[
            0xBE83_0380, // s_mov_b32 s3, 0
            0xD760_0004,
            0x0001_0B09, // v_readlane_b32 s4, v9, 5
            0xBEFC_0304, // s_mov_b32 m0, s4
            enc_interp_p1_f32(5, 0, 0, 1),
            enc_interp_p2_f32(5, 1, 0, 1),
        ]);
        isa.extend_from_slice(after_reload);
        isa.extend_from_slice(&enc_exp(0, 0xF, false, true, [4, 5, 6, 6]));
        isa.push(S_ENDPGM);
        isa.push(S_CODE_END);
        let dxbc = build_synthetic_nobc_table1_dxbc(0, &isa, None, &two_constants);
        let container = crate::dxbc::parse_dxbc_container(&dxbc).expect("parse PS");
        let dxil = container.dxil_bytes.expect("dxil chunk");
        compile_nobc_fssm_to_spirv(&container, dxil, ShaderStage::Fragment, None)
    };
    // `v6` for the export: a constant, then the mask as data.
    let constant = 0x7E0C_0280; // v_mov_b32 v6, 0
    let spv = compile(&[constant], &[]).expect("the mask only ever reaches m0");
    validate_spirv_if_available(&spv);
    for (after_copy, after_reload) in [
        (0x7E0C_0203, constant), // v_mov_b32 v6, s3
        (constant, 0x7E0C_0204), // v_mov_b32 v6, s4
        (constant, 0xBE85_037C), // s_mov_b32 s5, m0
    ] {
        assert!(matches!(
            compile(&[after_copy], &[after_reload]),
            Err(ShaderBridgeError::Unsupported(
                "NOBC FSSM user SGPR binding layout unavailable: uncovered SGPR read"
            ))
        ));
    }
}

#[test]
fn compute_lane_swizzle_takes_no_lds_fallback() {
    let program = |words: &[u32]| {
        let bytes: Vec<u8> = words
            .iter()
            .chain(&[S_ENDPGM])
            .copied()
            .flat_map(u32::to_le_bytes)
            .collect();
        ir::build(&bytes, false, 256).expect("build ir")
    };
    let swizzle = [0xD8D4_005C, 0x0200_0001]; // ds_swizzle_b32 v2, v1 offset:92
    let lds_write = [0xD834_0000, 0x0000_0100]; // ds_write_b32 v0, v1
    let swizzle_only = program(&swizzle);
    assert_eq!(compute_lds_bytes(&swizzle_only, 0).expect("no size"), 0);
    // A stated size is kept, and any access of LDS still takes the fallback.
    assert_eq!(compute_lds_bytes(&swizzle_only, 4096).expect("size"), 4096);
    let mixed = program(&[swizzle, lds_write].concat());
    assert_eq!(
        compute_lds_bytes(&mixed, 0).expect("fallback"),
        COMPUTE_LDS_FALLBACK_BYTES
    );
}
