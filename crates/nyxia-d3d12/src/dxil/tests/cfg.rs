use super::*;

fn br(dest: usize) -> Vec<LlvmInst> {
    vec![LlvmInst::Br { dest }]
}

fn br_cond(true_bb: usize, false_bb: usize) -> Vec<LlvmInst> {
    vec![LlvmInst::BrCond {
        cond: 0,
        true_bb,
        false_bb,
    }]
}

fn ret() -> Vec<LlvmInst> {
    vec![LlvmInst::Ret(None)]
}

fn assert_unique_merges(cfg: &DxilCfg) {
    let mut seen: std::collections::HashSet<NodeId> = std::collections::HashSet::new();
    for (&h, &m) in &cfg.loop_merge_node {
        assert!(seen.insert(m), "duplicate loop merge {m:?} for header {h}");
        assert_ne!(
            m, cfg.loop_cont_node[&h],
            "loop header {h} merge equals continue target"
        );
    }
    for (&b, &m) in &cfg.sel_merge_node {
        assert!(
            seen.insert(m),
            "duplicate selection merge {m:?} for branch {b}"
        );
        for (&h, &c) in &cfg.loop_cont_node {
            assert_ne!(
                m, c,
                "selection merge {m:?} for branch {b} collides with continue of loop {h}"
            );
        }
    }
}

#[test]
fn cfg_unit_shape_a1_and_a2_do_while_latches() {
    // Shape A1: 0 -> 1 -> 2 -> {3, 1}, 3: ret
    let a1 = vec![br(1), br(2), br_cond(3, 1), ret()];
    let cfg = DxilCfg::analyze(&a1).expect("Shape A1");
    assert!(cfg.dominates(0, 1) && cfg.dominates(1, 2) && cfg.dominates(2, 3));
    assert!(matches!(cfg.loop_cont_node[&1], NodeId::Synth(_)));
    assert_eq!(cfg.loop_merge_node[&1], NodeId::Real(3));
    assert!(matches!(cfg.sel_merge_node[&2], NodeId::Synth(_)));
    assert_unique_merges(&cfg);

    // Shape A2: 0 -> 1 -> 2 -> {4, 3}, 3 -> 1, 4: ret
    let a2 = vec![br(1), br(2), br_cond(4, 3), br(1), ret()];
    let cfg = DxilCfg::analyze(&a2).expect("Shape A2");
    assert_eq!(cfg.loop_cont_node[&1], NodeId::Real(3));
    assert_eq!(cfg.loop_merge_node[&1], NodeId::Real(4));
    assert!(matches!(cfg.sel_merge_node[&2], NodeId::Synth(_)));
    assert_unique_merges(&cfg);
}

#[test]
fn cfg_unit_shape_b_header_split_and_shape_c_shared_join() {
    // Shape C:
    // 0 -> 1 (H_out, split) -> {2, 4}
    // 2 -> 3 (H_in1) -> {4 (J), 3}
    // 4 -> 5 (H_in2) -> {6, 5}
    // 6 (L_out) -> {7 (exit), 1}
    // 7: ret
    let blocks = vec![
        br(1),         // 0
        br_cond(2, 4), // 1: H_out (split!)
        br(3),         // 2
        br_cond(4, 3), // 3: H_in1 (self-loop, exits to J=4)
        br(5),         // 4: J
        br_cond(6, 5), // 5: H_in2 (self-loop, exits to L_out=6)
        br_cond(7, 1), // 6: L_out
        ret(),         // 7: exit
    ];
    let cfg = DxilCfg::analyze(&blocks).expect("Shape C");
    assert!(cfg.loop_hdr_split.contains(&1));
    assert_eq!(cfg.loop_merge_node[&1], NodeId::Real(7));
    assert_eq!(cfg.sel_merge_node[&1], NodeId::Real(4));
    assert!(matches!(cfg.loop_merge_node[&3], NodeId::Synth(_)));
    assert_eq!(cfg.loop_merge_node[&5], NodeId::Real(6));
    assert_unique_merges(&cfg);

    // Verify emission ordering inside synth_after[3] and synth_after[6].
    for list in cfg.synth_after.values() {
        for w in list.windows(2) {
            let sa = &cfg.synth_blocks[w[0]];
            let sb = &cfg.synth_blocks[w[1]];
            let ka = (std::cmp::Reverse(cfg.rpo_pos[sa.owner]), sa.kind as u8);
            let kb = (std::cmp::Reverse(cfg.rpo_pos[sb.owner]), sb.kind as u8);
            assert!(ka <= kb, "synth_after out of order: {sa:?} before {sb:?}");
        }
    }
}

#[test]
fn cfg_unit_shape_d_and_multiple_sel_merge_synth() {
    // Shape D: 0 -> {1, 4}, 1 -> {2, 4}, 2 -> {3, 4}, 3 -> 4, 4: ret
    let d = vec![br_cond(1, 4), br_cond(2, 4), br_cond(3, 4), br(4), ret()];
    let cfg = DxilCfg::analyze(&d).expect("Shape D");
    assert_eq!(cfg.sel_merge_node[&0], NodeId::Real(4));
    assert!(matches!(cfg.sel_merge_node[&1], NodeId::Synth(_)));
    assert!(matches!(cfg.sel_merge_node[&2], NodeId::Synth(_)));
    assert_unique_merges(&cfg);

    // Multiple sel_merge_synth in one loop:
    // 0 -> 1, 1 -> {2, 3}, 2 -> {4, 5}, 3 -> {6, 7}, 4,5,6,7 -> 1
    let m = vec![
        br(1),
        br_cond(2, 3),
        br_cond(4, 5),
        br_cond(6, 7),
        br(1),
        br(1),
        br(1),
        br(1),
    ];
    // Wait: add an exit edge so loop 1 has a structured exit.
    let mut m_with_exit = m;
    m_with_exit[7] = br_cond(8, 1);
    m_with_exit.push(ret());
    let cfg_m = DxilCfg::analyze(&m_with_exit).expect("multi sel_merge_synth");
    assert_unique_merges(&cfg_m);
}

#[test]
fn cfg_unit_rejects_irreducible_multi_exit_and_multilevel_break() {
    // Irreducible: 0 -> {1, 2}, 1 -> {2, 3}, 2 -> {1, 3}, 3: ret
    let irred = vec![br_cond(1, 2), br_cond(2, 3), br_cond(1, 3), ret()];
    assert!(matches!(
        DxilCfg::analyze(&irred),
        Err(ShaderBridgeError::UnsupportedDxil(
            "irreducible control flow in DXIL"
        ))
    ));

    // Multi-exit: 0 -> 1, 1 -> {2, 3}, 2 -> {1, 4}, 3: ret, 4: ret
    let mut multi_types = vec![LlvmType::Void, LlvmType::Integer(32)];
    let mut multi_func = LlvmFunction {
        name: None,
        ty_id: 0,
        is_proto: false,
        val_id: 0,
        blocks: vec![br(1), br_cond(2, 3), br_cond(1, 4), ret(), ret()],
        cur_bb: 5,
        val_types: vec![1],
        consts: HashMap::new(),
    };
    let multi_meta =
        crate::dxil_cfg::normalize_cfg(&mut multi_types, &mut multi_func).expect("multi_exit");
    let multi_cfg =
        DxilCfg::analyze_with_meta(&multi_func.blocks, &multi_meta).expect("multi_exit cfg");
    assert_unique_merges(&multi_cfg);

    // Multi-level break: outer 1 exits to 4; inner 2 exits directly to 4.
    let mut ml_types = vec![LlvmType::Void, LlvmType::Integer(32)];
    let mut ml_func = LlvmFunction {
        name: None,
        ty_id: 0,
        is_proto: false,
        val_id: 0,
        blocks: vec![
            br(1),         // 0
            br(2),         // 1: outer
            br_cond(3, 4), // 2: inner exits straight to outer exit 4
            br_cond(2, 1), // 3: inner latch or outer latch
            ret(),         // 4
        ],
        cur_bb: 5,
        val_types: vec![1],
        consts: HashMap::new(),
    };
    let ml_meta = crate::dxil_cfg::normalize_cfg(&mut ml_types, &mut ml_func).expect("multilevel");
    let ml_cfg = DxilCfg::analyze_with_meta(&ml_func.blocks, &ml_meta).expect("multilevel cfg");
    assert_unique_merges(&ml_cfg);
}

#[test]
fn cfg_unit_backedge_contraction_topologies_and_multistep() {
    // Topology 1: outer if around loop with dedicated continue block.
    // 0 -> {1, 4}, 1 -> 2, 2 -> {4, 3}, 3 -> 1, 4: ret
    let t1 = vec![br_cond(1, 4), br(2), br_cond(4, 3), br(1), ret()];
    let cfg1 = DxilCfg::analyze(&t1).expect("outer if + dedicated continue");
    assert_eq!(cfg1.sel_merge_node[&0], NodeId::Real(4));
    assert!(matches!(cfg1.loop_merge_node[&1], NodeId::Synth(_)));
    assert_eq!(cfg1.loop_cont_node[&1], NodeId::Real(3));
    assert_unique_merges(&cfg1);

    // Topology 2: chained early exits before nested bottom-tested loops with dedicated continues.
    let t2 = vec![
        br_cond(1, 10), // 0: B0
        br_cond(10, 2), // 1: B1
        br_cond(3, 6),  // 2: H_out (split)
        br(4),          // 3: B_pre1
        br_cond(6, 5),  // 4: H_in1
        br(4),          // 5: C_in1
        br(7),          // 6: J
        br_cond(9, 8),  // 7: H_in2
        br(7),          // 8: C_in2
        br_cond(10, 2), // 9: L_out
        ret(),          // 10: Exit
    ];
    let cfg2 = DxilCfg::analyze(&t2).expect("chained exits + nested dedicated continues");
    assert!(cfg2.loop_hdr_split.contains(&2));
    assert_eq!(cfg2.sel_merge_node[&0], NodeId::Real(10));
    assert!(matches!(cfg2.sel_merge_node[&1], NodeId::Synth(_)));
    assert!(matches!(cfg2.loop_merge_node[&2], NodeId::Synth(_)));
    assert_eq!(cfg2.sel_merge_node[&2], NodeId::Real(6));
    assert!(matches!(cfg2.loop_merge_node[&4], NodeId::Synth(_)));
    assert_eq!(cfg2.loop_cont_node[&4], NodeId::Real(5));
    assert_eq!(cfg2.loop_merge_node[&7], NodeId::Real(9));
    assert_eq!(cfg2.loop_cont_node[&7], NodeId::Real(8));
    assert!(matches!(cfg2.sel_merge_node[&9], NodeId::Synth(_)));
    assert_unique_merges(&cfg2);

    // Topology 3: outer loop with header if, inner loop with dedicated continue, fwd_leaves.
    // 0 -> 1, 1 -> {2, 5}, 2 -> {4, 3}, 3 -> 2, 4 -> 1, 5 -> {6, 1}, 6: ret
    let t3 = vec![
        br(1),         // 0
        br_cond(2, 5), // 1: H_out (split)
        br_cond(4, 3), // 2: H_in
        br(2),         // 3: C_in
        br(1),         // 4: L1
        br_cond(6, 1), // 5: L2
        ret(),         // 6: Exit
    ];
    let cfg3 = DxilCfg::analyze(&t3).expect("outer loop if + inner dedicated continue");
    assert!(cfg3.loop_hdr_split.contains(&1));
    assert_eq!(cfg3.loop_merge_node[&1], NodeId::Real(6));
    assert_eq!(cfg3.loop_cont_node[&2], NodeId::Real(3));
    assert_eq!(cfg3.loop_merge_node[&2], NodeId::Real(4));
    assert!(matches!(cfg3.sel_merge_node[&1], NodeId::Synth(_)));
    assert_unique_merges(&cfg3);

    // Multi-step contraction: inner loop exits directly to enclosing loop header `h_out`.
    // 0 -> {1, 4}, 1 (h_out) -> {2, 4}, 2 (h_in) -> {1, 3}, 3 (c_in) -> 2, 4: exit
    // Here loop_body[2] = {2, 3}, loop_exit[2] = 1 (h_out), loop_exit[1] = 4.
    // For u = 3 -> v = 2: both 2 and 1 dominate 3!
    // Single-step contraction 3 -> 1 would leave a cycle; multi-step resolves 3 -> 1 -> 4.
    let multistep = vec![
        br_cond(1, 4), // 0: outer if
        br_cond(2, 4), // 1: h_out (exits to 4)
        br_cond(1, 3), // 2: h_in (exits directly to h_out = 1)
        br(2),         // 3: c_in (dedicated continue backedge to 2)
        ret(),         // 4: exit
    ];
    // Directly verify contract_backedge_target multi-step walk & stop_header guard.
    let mut loop_exit = HashMap::new();
    loop_exit.insert(2, 1);
    loop_exit.insert(1, 4);
    // Dominance timestamps for 0 -> 1 -> 2 -> 3, 0 -> 4:
    let reachable = vec![true, true, true, true, true];
    let dom_tin = vec![0, 1, 2, 3, 4];
    let dom_tout = vec![5, 4, 4, 4, 5];
    let outer_body: std::collections::HashSet<usize> = [1, 2, 3].into_iter().collect();
    // Global contraction walks 2 -> 1 -> 4.
    assert_eq!(
        DxilCfg::contract_backedge_target(
            3, 2, &loop_exit, None, None, &reachable, &dom_tin, &dom_tout
        ),
        Some(4)
    );
    // Inside h_out scope with stop_header = Some(1), walking 2 -> 1 stops cleanly with None.
    assert_eq!(
        DxilCfg::contract_backedge_target(
            3,
            2,
            &loop_exit,
            Some(1),
            Some(&outer_body),
            &reachable,
            &dom_tin,
            &dom_tout
        ),
        None
    );
    // Fail-safe: a synthetic cyclic `loop_exit` map must terminate and return None.
    let mut cyclic_exit = HashMap::new();
    cyclic_exit.insert(2, 1);
    cyclic_exit.insert(1, 2);
    assert_eq!(
        DxilCfg::contract_backedge_target(
            3,
            2,
            &cyclic_exit,
            None,
            None,
            &reachable,
            &dom_tin,
            &dom_tout
        ),
        None
    );
    // Full analyze succeeds cleanly with unique merges and no cycles.
    let cfg_ms = DxilCfg::analyze(&multistep).expect("multi-step contraction CFG");
    assert_eq!(cfg_ms.sel_merge_node[&0], NodeId::Real(4));
    assert!(matches!(cfg_ms.loop_merge_node[&1], NodeId::Synth(_)));
    assert_eq!(cfg_ms.loop_cont_node[&2], NodeId::Real(3));
    assert!(matches!(cfg_ms.loop_merge_node[&2], NodeId::Synth(_)));
    assert_unique_merges(&cfg_ms);
}

#[test]
fn cfg_unit_post_analysis_rejects_unnormalized_overlapping_selection() {
    // Unnormalized Shape 1: 0 -> {2, 1}, 1 -> {2, 3}, 2 -> 3, 3: ret
    // Direct DxilCfg::analyze (bypassing normalize_cfg) must fail closed via
    // verify_structured_selection_exits.
    let shape1 = vec![br_cond(2, 1), br_cond(2, 3), br(3), ret()];
    assert!(matches!(
        DxilCfg::analyze(&shape1),
        Err(ShaderBridgeError::UnsupportedDxil(
            "branch without structured merge block in DXIL"
        ))
    ));
}

#[test]
fn root_table_push_sources_coalesce_multi_range_offsets() {
    use gantry_host_api::pipeline::TableRange;
    let mut cbv = HashMap::new();
    let mut srv = HashMap::new();
    let mut uav = HashMap::new();
    let mut smp = HashMap::new();
    let view_ranges = [
        TableRange::new(DescriptorKind::ConstantBufferView, 2),
        TableRange::new(DescriptorKind::ShaderResourceView, 3),
        TableRange::new(DescriptorKind::UnorderedAccessView, 1),
    ];
    populate_root_table_push_sources(
        7,
        10,
        2,
        &view_ranges,
        &mut cbv,
        &mut srv,
        &mut uav,
        &mut smp,
    );
    assert!(matches!(
        cbv.get(&(10, 2)),
        Some(CbvSource::Buffer(BufferSource::TableSlot {
            member_idx: 7,
            byte_offset: 0,
        }))
    ));
    assert!(matches!(
        cbv.get(&(11, 2)),
        Some(CbvSource::Buffer(BufferSource::TableSlot {
            member_idx: 7,
            byte_offset: 32,
        }))
    ));
    assert!(matches!(
        srv.get(&(10, 2)),
        Some(BufferSource::TableSlot {
            member_idx: 7,
            byte_offset: 64,
        })
    ));
    assert!(matches!(
        srv.get(&(12, 2)),
        Some(BufferSource::TableSlot {
            member_idx: 7,
            byte_offset: 128,
        })
    ));
    assert!(matches!(
        uav.get(&(10, 2)),
        Some(BufferSource::TableSlot {
            member_idx: 7,
            byte_offset: 160,
        })
    ));

    let smp_ranges = [
        TableRange::new(DescriptorKind::Sampler, 2),
        TableRange::new(DescriptorKind::Sampler, 2),
    ];
    populate_root_table_push_sources(8, 4, 0, &smp_ranges, &mut cbv, &mut srv, &mut uav, &mut smp);
    assert!(matches!(
        smp.get(&(4, 0)),
        Some(SamplerSource::TableSlot {
            member_idx: 8,
            byte_offset: 0,
        })
    ));
    assert!(matches!(
        smp.get(&(6, 0)),
        Some(SamplerSource::TableSlot {
            member_idx: 8,
            byte_offset: 32,
        })
    ));
    assert!(matches!(
        smp.get(&(7, 0)),
        Some(SamplerSource::TableSlot {
            member_idx: 8,
            byte_offset: 48,
        })
    ));
}

#[test]
fn root_signature_same_register_in_distinct_spaces_maps_to_distinct_slots() {
    use crate::dxbc::SpvBuilder;
    use crate::root_sig::{NyrsRootSignature, RootParamMeta};
    use gantry_host_api::descriptor::SamplerDesc;
    use gantry_host_api::pipeline::{StaticSampler, TableRange};

    let rs = NyrsRootSignature {
        parameters: vec![
            // Root SRVs at t0 in space0 and space1
            RootParamMeta::Srv {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Srv {
                shader_register: 0,
                register_space: 1,
            },
            // Root UAVs at u0 in space0 and space1
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 1,
            },
            // Descriptor tables at t1/u1/s1 in space0 and space2
            RootParamMeta::Table {
                shader_register: 1,
                register_space: 0,
                ranges: vec![
                    TableRange::new(DescriptorKind::ShaderResourceView, 1),
                    TableRange::new(DescriptorKind::UnorderedAccessView, 1),
                ],
            },
            RootParamMeta::Table {
                shader_register: 1,
                register_space: 2,
                ranges: vec![
                    TableRange::new(DescriptorKind::ShaderResourceView, 1),
                    TableRange::new(DescriptorKind::UnorderedAccessView, 1),
                ],
            },
            RootParamMeta::Table {
                shader_register: 1,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::Sampler, 1)],
            },
            RootParamMeta::Table {
                shader_register: 1,
                register_space: 2,
                ranges: vec![TableRange::new(DescriptorKind::Sampler, 1)],
            },
        ],
        static_samplers: vec![
            StaticSampler {
                shader_register: 0,
                register_space: 0,
                desc: SamplerDesc::default(),
            },
            StaticSampler {
                shader_register: 0,
                register_space: 1,
                desc: SamplerDesc::default(),
            },
        ],
    };

    let mut b = SpvBuilder::new();
    let ty_u32 = b.alloc();
    let ty_v2u32 = b.alloc();
    let ty_v4u32 = b.alloc();
    let mut iface_vars = Vec::new();
    let root = build_root_block(
        &mut b,
        ty_u32,
        ty_v2u32,
        ty_v4u32,
        true,
        Some(&rs),
        &mut iface_vars,
    );

    // Root SRV t0 space0 vs space1 -> distinct push-constant members
    assert!(matches!(
        root.srv_sources.get(&(0, 0)),
        Some(BufferSource::RootDescriptor { member_idx: 0 })
    ));
    assert!(matches!(
        root.srv_sources.get(&(0, 1)),
        Some(BufferSource::RootDescriptor { member_idx: 1 })
    ));
    // Root UAV u0 space0 vs space1 -> distinct push-constant members
    assert!(matches!(
        root.uav_sources.get(&(0, 0)),
        Some(BufferSource::RootDescriptor { member_idx: 2 })
    ));
    assert!(matches!(
        root.uav_sources.get(&(0, 1)),
        Some(BufferSource::RootDescriptor { member_idx: 3 })
    ));
    // Table SRV t1 space0 vs space2 -> distinct table members
    assert!(matches!(
        root.srv_sources.get(&(1, 0)),
        Some(BufferSource::TableSlot {
            member_idx: 4,
            byte_offset: 0,
        })
    ));
    assert!(matches!(
        root.srv_sources.get(&(1, 2)),
        Some(BufferSource::TableSlot {
            member_idx: 5,
            byte_offset: 0,
        })
    ));
    // Table UAV u1 space0 vs space2 -> distinct table members
    assert!(matches!(
        root.uav_sources.get(&(1, 0)),
        Some(BufferSource::TableSlot {
            member_idx: 4,
            byte_offset: 32,
        })
    ));
    assert!(matches!(
        root.uav_sources.get(&(1, 2)),
        Some(BufferSource::TableSlot {
            member_idx: 5,
            byte_offset: 32,
        })
    ));
    // Table sampler s1 space0 vs space2 -> distinct table members
    assert!(matches!(
        root.sampler_sources.get(&(1, 0)),
        Some(SamplerSource::TableSlot {
            member_idx: 6,
            byte_offset: 0,
        })
    ));
    assert!(matches!(
        root.sampler_sources.get(&(1, 2)),
        Some(SamplerSource::TableSlot {
            member_idx: 7,
            byte_offset: 0,
        })
    ));
    // Static sampler s0 space0 vs space1 -> distinct byte offsets in static-sampler member
    assert!(matches!(
        root.sampler_sources.get(&(0, 0)),
        Some(SamplerSource::StaticSampler {
            member_idx: 8,
            byte_offset: 0,
        })
    ));
    assert!(matches!(
        root.sampler_sources.get(&(0, 1)),
        Some(SamplerSource::StaticSampler {
            member_idx: 8,
            byte_offset: 16,
        })
    ));
    // Unmapped spaces do not alias
    assert!(!root.srv_sources.contains_key(&(0, 2)));
    assert!(!root.uav_sources.contains_key(&(0, 2)));
    assert!(!root.sampler_sources.contains_key(&(0, 2)));
}
