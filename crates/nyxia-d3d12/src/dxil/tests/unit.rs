use super::*;

fn dummy_header() -> DxilProgramHeader {
    DxilProgramHeader {
        stage: ShaderStage::Compute,
        major: 6,
        minor: 0,
        size_in_uint32: 0,
        dxil_magic: DXIL_MAGIC,
        dxil_version: 0,
        bitcode_offset: 0,
        bitcode_size: 0,
    }
}

fn func(
    val_id: usize,
    ty_id: usize,
    blocks: Vec<Vec<LlvmInst>>,
    val_types: Vec<usize>,
    consts: HashMap<usize, LlvmConst>,
    name: &str,
) -> LlvmFunction {
    LlvmFunction {
        name: Some(name.to_string()),
        ty_id,
        is_proto: false,
        val_id,
        blocks,
        cur_bb: 0,
        val_types,
        consts,
    }
}

fn module(
    types: Vec<LlvmType>,
    functions: Vec<LlvmFunction>,
    global_value_count: usize,
    global_consts: HashMap<usize, LlvmConst>,
    entry_val: Option<usize>,
) -> DxilModule {
    let mut function_by_val = HashMap::new();
    for (idx, f) in functions.iter().enumerate() {
        function_by_val.insert(f.val_id, idx);
    }
    DxilModule {
        header: dummy_header(),
        thread_group: [1, 1, 1],
        wave_size: None,
        resources: Vec::new(),
        types,
        global_consts,
        global_vars: HashMap::new(),
        global_var_metas: HashMap::new(),
        aliases: HashMap::new(),
        value_names: HashMap::new(),
        global_value_count,
        functions,
        function_by_val,
        entry_val,
    }
}

fn fn_type(ret: usize, params: &[usize]) -> LlvmType {
    LlvmType::Function {
        ret,
        params: params.to_vec(),
        vararg: false,
    }
}

#[test]
fn inliner_remaps_helper_values_constants_and_dense_val_types() {
    let types = vec![
        LlvmType::Void,
        LlvmType::Integer(32),
        fn_type(1, &[1]),
        fn_type(0, &[]),
    ];
    let mut global_consts = HashMap::new();
    global_consts.insert(2, LlvmConst::Int(1, 0));
    global_consts.insert(3, LlvmConst::Int(1, 1));

    let entry = func(
        0,
        3,
        vec![vec![
            LlvmInst::Call {
                res_id: 4,
                ty: 1,
                callee: 1,
                args: vec![3],
                fnty: None,
            },
            LlvmInst::Call {
                res_id: 5,
                ty: 1,
                callee: 1,
                args: vec![4],
                fnty: None,
            },
            LlvmInst::Ret(None),
        ]],
        vec![3, 2, 1, 1, 1, 1],
        HashMap::new(),
        "main",
    );
    let mut helper_consts = HashMap::new();
    helper_consts.insert(5, LlvmConst::Aggregate(vec![2, 7, 4]));
    helper_consts.insert(
        6,
        LlvmConst::CeGep {
            ptr: 2,
            indices: vec![3, 7],
        },
    );
    helper_consts.insert(7, LlvmConst::Int(1, 1));
    let helper = func(
        1,
        2,
        vec![vec![
            LlvmInst::BinOp {
                res_id: 8,
                ty: 1,
                lhs: 4,
                rhs: 7,
                opcode: 0,
            },
            LlvmInst::Ret(Some(8)),
        ]],
        vec![3, 2, 1, 1, 1, 1, 1, 1, 1],
        helper_consts,
        "helper_sum",
    );
    let m = module(types, vec![entry, helper], 4, global_consts, Some(0));
    let inlined = inline_entry_calls(&m).expect("inline helper calls");

    // Dense val_types length: 6 original entry IDs + two clones x (3 consts + 1 result).
    assert_eq!(inlined.val_types.len(), 14);
    assert!(inlined.val_types.iter().all(|&ty| ty < m.types.len()));
    assert_eq!(inlined.consts.len(), 6);
    assert_eq!(
        inlined.consts.get(&6),
        Some(&LlvmConst::Aggregate(vec![2, 8, 3]))
    );
    assert_eq!(
        inlined.consts.get(&7),
        Some(&LlvmConst::CeGep {
            ptr: 2,
            indices: vec![3, 8],
        })
    );
    assert_eq!(inlined.consts.get(&8), Some(&LlvmConst::Int(1, 1)));
    assert_eq!(
        inlined.consts.get(&10),
        Some(&LlvmConst::Aggregate(vec![2, 12, 9]))
    );
    assert_eq!(
        inlined.consts.get(&11),
        Some(&LlvmConst::CeGep {
            ptr: 2,
            indices: vec![3, 12],
        })
    );
    assert_eq!(inlined.consts.get(&12), Some(&LlvmConst::Int(1, 1)));

    let mut binops = Vec::new();
    let mut has_call = false;
    for inst in inlined.all_insts() {
        match inst {
            LlvmInst::BinOp {
                res_id,
                lhs,
                rhs,
                opcode,
                ..
            } => binops.push((*res_id, *lhs, *rhs, *opcode)),
            LlvmInst::Call { .. } => has_call = true,
            _ => {}
        }
    }
    assert!(!has_call, "all helper calls must be removed");
    assert_eq!(binops, vec![(9, 3, 8, 0), (13, 9, 12, 0)]);
    // Module-level globals and constants stay untouched below global_value_count.
    assert_eq!(m.global_consts.len(), 2);
    assert!(m.global_consts.contains_key(&2));
    assert!(m.global_consts.contains_key(&3));
}

#[test]
fn helper_remap_rejects_unresolved_local_values() {
    let mut map = HashMap::new();
    map.insert(6usize, 10usize);
    assert_eq!(
        remap_helper_value(2, 4, &map).unwrap(),
        2,
        "module-global id must remain unchanged"
    );
    assert_eq!(remap_helper_value(6, 4, &map).unwrap(), 10);
    match remap_helper_value(7, 4, &map).unwrap_err() {
        ShaderBridgeError::Malformed(msg) => {
            assert_eq!(msg, "unresolved helper value in DXIL");
        }
        other => panic!("unexpected error: {other:?}"),
    }
    match remap_helper_result(9, &map).unwrap_err() {
        ShaderBridgeError::Malformed(msg) => {
            assert_eq!(msg, "unresolved helper value in DXIL");
        }
        other => panic!("unexpected error: {other:?}"),
    }
    let bad_agg = LlvmConst::Aggregate(vec![2, 7]);
    match remap_helper_const(&bad_agg, 4, &map).unwrap_err() {
        ShaderBridgeError::Malformed(msg) => {
            assert_eq!(msg, "unresolved helper constant reference");
        }
        other => panic!("unexpected error: {other:?}"),
    }
    let bad_gep = LlvmConst::CeGep {
        ptr: 7,
        indices: vec![6],
    };
    assert!(matches!(
        remap_helper_const(&bad_gep, 4, &map),
        Err(ShaderBridgeError::Malformed(
            "unresolved helper constant reference"
        ))
    ));
    let good_gep = LlvmConst::CeGep {
        ptr: 2,
        indices: vec![3, 6],
    };
    assert_eq!(
        remap_helper_const(&good_gep, 4, &map).unwrap(),
        LlvmConst::CeGep {
            ptr: 2,
            indices: vec![3, 10],
        }
    );
}

#[test]
fn inliner_rewrites_split_block_phi_predecessors_and_substitutes_single_return() {
    let types = vec![
        LlvmType::Void,
        LlvmType::Integer(32),
        fn_type(1, &[]),
        fn_type(0, &[]),
    ];
    let mut global_consts = HashMap::new();
    global_consts.insert(2, LlvmConst::Int(1, 0));
    let entry = func(
        0,
        3,
        vec![
            vec![
                LlvmInst::Phi {
                    res_id: 3,
                    ty: 1,
                    incoming: vec![(2, 0)],
                },
                LlvmInst::Call {
                    res_id: 4,
                    ty: 1,
                    callee: 1,
                    args: Vec::new(),
                    fnty: None,
                },
                LlvmInst::Ret(None),
            ],
            vec![
                LlvmInst::Phi {
                    res_id: 5,
                    ty: 1,
                    incoming: vec![(4, 0)],
                },
                LlvmInst::Ret(None),
            ],
        ],
        vec![3, 2, 1, 1, 1, 1],
        HashMap::new(),
        "main",
    );
    let helper = func(
        1,
        2,
        vec![vec![LlvmInst::Ret(Some(2))]],
        vec![3, 2, 1],
        HashMap::new(),
        "helper_const",
    );
    let m = module(types, vec![entry, helper], 3, global_consts, Some(0));
    let inlined = inline_entry_calls(&m).expect("inline single-return helper");
    // Original blocks: 0 (split), 1 (successor). New: cont_bb=2, helper_entry=3.
    assert_eq!(inlined.blocks.len(), 4);
    assert!(matches!(
        inlined.blocks[0].last(),
        Some(LlvmInst::Br { dest: 3 })
    ));
    match &inlined.blocks[0][0] {
        LlvmInst::Phi { incoming, .. } => assert_eq!(incoming, &vec![(2, 2)]),
        other => panic!("expected phi in split block, got {other:?}"),
    }
    match &inlined.blocks[1][0] {
        LlvmInst::Phi { incoming, .. } => {
            assert_eq!(incoming, &vec![(2, 2)], "successor phi value/pred remapped")
        }
        other => panic!("expected phi in successor block, got {other:?}"),
    }
    assert!(matches!(
        inlined.blocks[2].as_slice(),
        [LlvmInst::Ret(None)]
    ));
    assert!(matches!(
        inlined.blocks[3].as_slice(),
        [LlvmInst::Br { dest: 2 }]
    ));
}

#[test]
fn inliner_binds_multi_return_scalar_with_continuation_phi_edges() {
    let types = vec![
        LlvmType::Void,
        LlvmType::Integer(32),
        fn_type(1, &[]),
        fn_type(0, &[]),
    ];
    let mut global_consts = HashMap::new();
    global_consts.insert(2, LlvmConst::Int(1, 0));
    let entry = func(
        0,
        3,
        vec![vec![
            LlvmInst::Call {
                res_id: 3,
                ty: 1,
                callee: 1,
                args: Vec::new(),
                fnty: None,
            },
            LlvmInst::Ret(None),
        ]],
        vec![3, 2, 1, 1],
        HashMap::new(),
        "main",
    );
    let helper = func(
        1,
        2,
        vec![vec![LlvmInst::Ret(Some(2))], vec![LlvmInst::Ret(Some(2))]],
        vec![3, 2, 1],
        HashMap::new(),
        "helper_branch",
    );
    let m = module(types, vec![entry, helper], 3, global_consts, Some(0));
    let inlined = inline_entry_calls(&m).expect("inline multi-return scalar helper");
    // Blocks: 0 split entry (Br helper_entry=2), 1 cont_bb, 2/3 cloned return blocks.
    assert_eq!(inlined.blocks.len(), 4);
    assert!(matches!(
        inlined.blocks[0].as_slice(),
        [LlvmInst::Br { dest: 2 }]
    ));
    match inlined.blocks[1].as_slice() {
        [
            LlvmInst::Phi {
                res_id,
                ty,
                incoming,
            },
            LlvmInst::Ret(None),
        ] => {
            assert_eq!(*res_id, 3);
            assert_eq!(*ty, 1);
            assert_eq!(incoming, &vec![(2, 2), (2, 3)]);
        }
        other => panic!("expected continuation phi, got {other:?}"),
    }
    assert!(matches!(
        inlined.blocks[2].as_slice(),
        [LlvmInst::Br { dest: 1 }]
    ));
    assert!(matches!(
        inlined.blocks[3].as_slice(),
        [LlvmInst::Br { dest: 1 }]
    ));
}

#[test]
fn inline_budget_check_enforces_static_limits() {
    assert!(inline_budget_check(0, 0, 0, 0).is_ok());
    assert!(inline_budget_check(MAX_INLINED_INSTRUCTIONS - 1, 1, 0, 0).is_ok());
    assert!(matches!(
        inline_budget_check(MAX_INLINED_INSTRUCTIONS, 1, 0, 0),
        Err(ShaderBridgeError::UnsupportedDxil(
            "DXIL inlining expansion limit exceeded"
        ))
    ));
    assert!(matches!(
        inline_budget_check(0, 0, MAX_INLINED_BLOCKS, 1),
        Err(ShaderBridgeError::UnsupportedDxil(
            "DXIL inlining expansion limit exceeded"
        ))
    ));
    assert!(matches!(
        inline_budget_check(usize::MAX, usize::MAX, usize::MAX, 1),
        Err(ShaderBridgeError::UnsupportedDxil(
            "DXIL inlining expansion limit exceeded"
        ))
    ));
}

#[test]
fn type_compatibility_is_bounded_on_cyclic_types() {
    let types = vec![
        LlvmType::Struct(vec![1]),
        LlvmType::Struct(vec![0]),
        LlvmType::Struct(vec![3]),
        LlvmType::Struct(vec![2]),
        LlvmType::Struct(vec![5, 6]),
        LlvmType::Integer(32),
        LlvmType::Integer(32),
        LlvmType::Struct(vec![8, 9]),
        LlvmType::Integer(32),
        LlvmType::Float,
    ];
    let m = module(types, Vec::new(), 0, HashMap::new(), None);
    assert!(types_compatible(&m, 0, 2), "isomorphic cyclic structs");
    assert!(!types_compatible(&m, 0, 4), "cyclic vs non-cyclic structs");
    assert!(!types_compatible(&m, 4, 7), "field type mismatch");
    assert!(!types_compatible(&m, 0, 99), "missing type id");
    assert!(types_compatible(&m, 0, 0), "identical type ids");
    assert!(types_compatible(&m, 4, 4));
}

#[test]
fn reachable_function_validation_is_iterative_for_deep_chains_and_cycles() {
    let depth = 12_000usize;
    let types = vec![
        LlvmType::Void,
        LlvmType::Function {
            ret: 0,
            params: Vec::new(),
            vararg: false,
        },
    ];
    let mut functions = Vec::with_capacity(depth);
    for i in 0..depth {
        let mut insts = Vec::new();
        if i + 1 < depth {
            insts.push(LlvmInst::Call {
                res_id: usize::MAX,
                ty: 0,
                callee: i + 1,
                args: Vec::new(),
                fnty: None,
            });
        }
        insts.push(LlvmInst::Ret(None));
        functions.push(LlvmFunction {
            name: Some(format!("f{i}")),
            ty_id: 1,
            is_proto: false,
            val_id: i,
            blocks: vec![insts],
            cur_bb: 0,
            val_types: vec![0; depth],
            consts: HashMap::new(),
        });
    }
    let m = module(types.clone(), functions, depth, HashMap::new(), Some(0));
    validate_reachable_functions(&m, 0).expect("deep acyclic chain validates iteratively");

    // Close the deep chain into a cycle: last helper calls entry again.
    let mut cyclic = m.clone();
    let last = cyclic.functions.last_mut().expect("last function");
    last.blocks[0].insert(
        0,
        LlvmInst::Call {
            res_id: usize::MAX,
            ty: 0,
            callee: 0,
            args: Vec::new(),
            fnty: None,
        },
    );
    assert!(matches!(
        validate_reachable_functions(&cyclic, 0),
        Err(ShaderBridgeError::UnsupportedDxil(
            "recursive or cyclic function call graph in DXIL"
        ))
    ));
}

#[test]
fn inliner_enforces_expansion_budget_on_actual_path() {
    let types = vec![
        LlvmType::Void,
        LlvmType::Integer(32),
        fn_type(1, &[]),
        fn_type(0, &[]),
    ];
    let mut global_consts = HashMap::new();
    global_consts.insert(2, LlvmConst::Int(1, 0));
    let mut insts = Vec::with_capacity(MAX_INLINED_INSTRUCTIONS + 2);
    insts.push(LlvmInst::Call {
        res_id: 3,
        ty: 1,
        callee: 1,
        args: Vec::new(),
        fnty: None,
    });
    insts.resize(MAX_INLINED_INSTRUCTIONS + 2, LlvmInst::Unreachable);
    let entry = func(0, 3, vec![insts], vec![3, 2, 1, 1], HashMap::new(), "main");
    let helper = func(
        1,
        2,
        vec![vec![LlvmInst::Ret(Some(2))]],
        vec![3, 2, 1],
        HashMap::new(),
        "helper_const",
    );
    let m = module(types, vec![entry, helper], 3, global_consts, Some(0));
    assert!(matches!(
        inline_entry_calls(&m),
        Err(ShaderBridgeError::UnsupportedDxil(
            "DXIL inlining expansion limit exceeded"
        ))
    ));
}

#[test]
fn dxil_header_maps_mesh_and_task_kinds_and_compile_explicitly_rejects_them() {
    let make_dxil = |kind: u32| -> Vec<u8> {
        let mut buf = Vec::with_capacity(28);
        let ver = (kind << 16) | (6 << 4) | 5;
        buf.extend_from_slice(&ver.to_le_bytes());
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.extend_from_slice(&DXIL_MAGIC.to_le_bytes());
        buf.extend_from_slice(&0x0001_0005u32.to_le_bytes());
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&LLVM_BITCODE_MAGIC);
        buf
    };

    let mesh_bytes = make_dxil(13);
    let task_bytes = make_dxil(14);
    let (mesh_raw, _) = parse_dxil_program_header_raw(&mesh_bytes).expect("parse mesh header");
    let (task_raw, _) = parse_dxil_program_header_raw(&task_bytes).expect("parse task header");
    assert_eq!(mesh_raw.stage, Some(ShaderStage::Mesh));
    assert_eq!(task_raw.stage, Some(ShaderStage::Task));

    let empty_container = DxbcContainer {
        inputs: Vec::new(),
        outputs: Vec::new(),
        shader_bytes: None,
        has_dxil: true,
        has_priv: false,
        dxil_bytes: Some(&mesh_bytes),
        priv_bytes: None,
        rdef_bytes: None,
        psv0_bytes: None,
    };
    assert!(matches!(
        compile_dxil_to_spirv_with_container(
            &empty_container,
            &mesh_bytes,
            ShaderStage::Mesh,
            None
        ),
        Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported DXIL shader kind"
        ))
    ));
    assert!(matches!(
        compile_dxil_to_spirv_with_container(
            &empty_container,
            &task_bytes,
            ShaderStage::Task,
            None
        ),
        Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported DXIL shader kind"
        ))
    ));
}
