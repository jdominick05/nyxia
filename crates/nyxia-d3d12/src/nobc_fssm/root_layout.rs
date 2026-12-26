use super::*;

pub(super) fn root_block_with_sampler_table(
    block: &RootBlock,
) -> Result<RootBlock, ShaderBridgeError> {
    if block.sampler_table.is_some() {
        return Ok(block.clone());
    }
    let mut shapes = Vec::with_capacity(block.fields.len());
    for f in &block.fields {
        let shape = match *f {
            RootField::Constants { count, .. } => RootShape::Constants(count),
            RootField::Descriptor { .. } => RootShape::Descriptor,
            RootField::Table { ranges, .. } => RootShape::Table(ranges),
            RootField::Heap { kind, .. } => RootShape::Heap(kind),
            _ => {
                return Err(ShaderBridgeError::Unsupported(
                    "NOBC FSSM unsupported root field kind",
                ));
            }
        };
        shapes.push(shape);
    }
    Ok(RootBlock::layout(&shapes, true)?)
}

/// Append a dedicated trailing 2-dword `RootShape::Constants(2)` field for opt-in
/// `BvhTelemetry::CountersAt` (`#1019`), preserving any trailing `sampler_table` flag.
/// Returns `(augmented_block, field_index)`.
pub(super) fn root_block_with_bvh_telemetry(
    block: &RootBlock,
) -> Result<(RootBlock, u32), ShaderBridgeError> {
    let mut shapes = Vec::with_capacity(block.fields.len() + 1);
    for f in &block.fields {
        let shape = match *f {
            RootField::Constants { count, .. } => RootShape::Constants(count),
            RootField::Descriptor { .. } => RootShape::Descriptor,
            RootField::Table { ranges, .. } => RootShape::Table(ranges),
            RootField::Heap { kind, .. } => RootShape::Heap(kind),
            _ => {
                return Err(ShaderBridgeError::Unsupported(
                    "NOBC FSSM unsupported root field kind",
                ));
            }
        };
        shapes.push(shape);
    }
    let field_idx = u32::try_from(shapes.len()).map_err(|_| {
        ShaderBridgeError::Unsupported("NOBC FSSM BVH telemetry field index overflow")
    })?;
    shapes.push(RootShape::Constants(
        crate::rt_control::BVH_TELEMETRY_BINDING_DWORDS,
    ));
    let augmented = RootBlock::layout(&shapes, block.sampler_table.is_some())?;
    Ok((augmented, field_idx))
}

fn root_block_from_nyrs(rs: &NyrsRootSignature) -> Result<RootBlock, ShaderBridgeError> {
    let mut shapes = Vec::with_capacity(rs.parameters.len());
    for param in &rs.parameters {
        let shape = match param {
            RootParamMeta::Constants { dword_count, .. } => {
                if *dword_count == 0 {
                    return Err(ShaderBridgeError::Unsupported(
                        "NOBC FSSM user SGPR binding layout unavailable: empty root constants",
                    ));
                }
                RootShape::Constants(*dword_count)
            }
            RootParamMeta::Cbv { .. } | RootParamMeta::Srv { .. } | RootParamMeta::Uav { .. } => {
                RootShape::Descriptor
            }
            RootParamMeta::Table { ranges, .. } => {
                if ranges.is_empty() || ranges.iter().any(|r| r.count == 0) {
                    return Err(ShaderBridgeError::Unsupported(
                        "NOBC FSSM user SGPR binding layout unavailable: empty descriptor table",
                    ));
                }
                ranges
                    .iter()
                    .try_fold(0u32, |acc, r| acc.checked_add(r.count))
                    .ok_or(ShaderBridgeError::Unsupported(
                        "NOBC FSSM user SGPR binding layout unavailable: descriptor table count overflow",
                    ))?;
                RootShape::Table(1)
            }
            RootParamMeta::ResourceHeap => RootShape::Heap(HeapKind::Resource),
            RootParamMeta::SamplerHeap => RootShape::Heap(HeapKind::Sampler),
        };
        shapes.push(shape);
    }
    Ok(RootBlock::layout(&shapes, !rs.static_samplers.is_empty())?)
}

fn resolve_heap_param(
    rs: &NyrsRootSignature,
    hint_param: u8,
    is_resource_heap: bool,
) -> Option<usize> {
    let matches_kind = |p: &RootParamMeta| -> bool {
        if is_resource_heap {
            matches!(p, RootParamMeta::ResourceHeap)
        } else {
            matches!(p, RootParamMeta::SamplerHeap)
        }
    };
    if rs
        .parameters
        .get(hint_param as usize)
        .is_some_and(matches_kind)
    {
        return Some(hint_param as usize);
    }
    let mut found = None;
    for (i, param) in rs.parameters.iter().enumerate() {
        if matches_kind(param) {
            if found.is_some() {
                return None;
            }
            found = Some(i);
        }
    }
    found
}

pub(super) fn build_root_layout_and_bindings(
    real_sgpr_reads: &BTreeSet<u8>,
    user_data: &[FssmUserDataEntry],
    table1: &[FssmTable1Entry],
    root_sig: Option<&NyrsRootSignature>,
    diag_ctx: &FssmSgprDiagCtx<'_>,
) -> Result<(RootBlock, Vec<(u8, SgprBinding)>), ShaderBridgeError> {
    let empty_scratch = BTreeSet::new();
    build_root_layout_and_bindings_with_scratch(
        real_sgpr_reads,
        &empty_scratch,
        user_data,
        table1,
        root_sig,
        diag_ctx,
    )
}

pub(super) fn build_root_layout_and_bindings_with_scratch(
    real_sgpr_reads: &BTreeSet<u8>,
    proven_scratch_sgprs: &BTreeSet<u8>,
    user_data: &[FssmUserDataEntry],
    table1: &[FssmTable1Entry],
    root_sig: Option<&NyrsRootSignature>,
    diag_ctx: &FssmSgprDiagCtx<'_>,
) -> Result<(RootBlock, Vec<(u8, SgprBinding)>), ShaderBridgeError> {
    let required_reads: BTreeSet<u8> = real_sgpr_reads
        .iter()
        .copied()
        .filter(|s| !proven_scratch_sgprs.contains(s))
        .collect();
    let real_sgpr_reads = &required_reads;
    if real_sgpr_reads.is_empty() {
        let root_block = match root_sig {
            Some(rs) => root_block_from_nyrs(rs)?,
            None => RootBlock::layout(&[], false)?,
        };
        return Ok((root_block, Vec::new()));
    }
    if !table1.is_empty() {
        return build_root_layout_and_bindings_table1(real_sgpr_reads, table1, root_sig, diag_ctx);
    }
    if user_data.is_empty() {
        if crate::trace::d3d12_trace_enabled() && !SGPR_DIAG_DEDUPER.is_full(Some(diag_ctx.stage)) {
            let uncovered: Vec<u8> = real_sgpr_reads.iter().copied().collect();
            maybe_emit_fssm_sgpr_diag(
                diag_ctx,
                "missing_user_data",
                &uncovered,
                real_sgpr_reads,
                user_data,
                root_sig,
            );
        }
        return Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM user SGPR binding layout unavailable: missing user-data table",
        ));
    }

    let mut covered = [false; FIRST_SPECIAL_SGPR as usize];
    for entry in user_data {
        let end = entry.sgpr_start + entry.dword_count;
        for sgpr in entry.sgpr_start..end {
            covered[sgpr as usize] = true;
        }
    }
    if real_sgpr_reads.iter().any(|&sgpr| !covered[sgpr as usize]) {
        if crate::trace::d3d12_trace_enabled() && !SGPR_DIAG_DEDUPER.is_full(Some(diag_ctx.stage)) {
            let uncovered: Vec<u8> = real_sgpr_reads
                .iter()
                .copied()
                .filter(|&sgpr| !covered[sgpr as usize])
                .collect();
            maybe_emit_fssm_sgpr_diag(
                diag_ctx,
                "uncovered_sgpr",
                &uncovered,
                real_sgpr_reads,
                user_data,
                root_sig,
            );
        }
        return Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM user SGPR binding layout unavailable: uncovered SGPR read",
        ));
    }

    let entry_is_read = |entry: &FssmUserDataEntry| -> bool {
        let end = entry.sgpr_start + entry.dword_count;
        (entry.sgpr_start..end).any(|sgpr| real_sgpr_reads.contains(&(sgpr as u8)))
    };

    if let Some(rs) = root_sig {
        let root_block = root_block_from_nyrs(rs)?;
        let mut bindings = Vec::new();
        for entry in user_data {
            if !entry_is_read(entry) {
                continue;
            }
            let Some(param) = rs.parameters.get(entry.param_index as usize) else {
                maybe_emit_fssm_sgpr_diag(
                    diag_ctx,
                    "param_oob",
                    &[],
                    real_sgpr_reads,
                    user_data,
                    root_sig,
                );
                return Err(ShaderBridgeError::Unsupported(
                    "NOBC FSSM user SGPR binding layout unavailable: param_index out of bounds",
                ));
            };
            let field = entry.param_index as usize;
            match param {
                RootParamMeta::Constants { dword_count, .. }
                    if entry
                        .root_dword_offset
                        .checked_add(entry.dword_count)
                        .is_some_and(|end| end <= *dword_count) =>
                {
                    for i in 0..entry.dword_count {
                        bindings.push((
                            (entry.sgpr_start + i) as u8,
                            SgprBinding::Constant {
                                field,
                                dword: entry.root_dword_offset + i,
                            },
                        ));
                    }
                }
                RootParamMeta::Cbv { .. }
                | RootParamMeta::Srv { .. }
                | RootParamMeta::Uav { .. }
                    if entry.root_dword_offset == 0
                        && (entry.dword_count == 2 || entry.dword_count == 4) =>
                {
                    for i in 0..entry.dword_count {
                        bindings.push((
                            (entry.sgpr_start + i) as u8,
                            SgprBinding::Descriptor { field, dword: i },
                        ));
                    }
                }
                RootParamMeta::Table { ranges, .. }
                    if !ranges.is_empty()
                        && entry.dword_count == 1
                        && entry.root_dword_offset == 0 =>
                {
                    bindings.push((
                        entry.sgpr_start as u8,
                        SgprBinding::TablePtr32 { field, range: 0 },
                    ));
                }
                RootParamMeta::Table { ranges, .. }
                    if !ranges.is_empty()
                        && entry.dword_count == 2
                        && entry.root_dword_offset == 0 =>
                {
                    bindings.push((
                        entry.sgpr_start as u8,
                        SgprBinding::TableLo { field, range: 0 },
                    ));
                    bindings.push((
                        (entry.sgpr_start + 1) as u8,
                        SgprBinding::TableHi { field, range: 0 },
                    ));
                }
                RootParamMeta::ResourceHeap | RootParamMeta::SamplerHeap
                    if entry.root_dword_offset == 0 && entry.dword_count == 1 =>
                {
                    bindings.push((
                        entry.sgpr_start as u8,
                        SgprBinding::Heap(HeapBinding::Ptr32 { field }),
                    ));
                }
                RootParamMeta::ResourceHeap | RootParamMeta::SamplerHeap
                    if entry.root_dword_offset == 0 && entry.dword_count == 2 =>
                {
                    bindings.push((
                        entry.sgpr_start as u8,
                        SgprBinding::Heap(HeapBinding::Lo { field }),
                    ));
                    bindings.push((
                        (entry.sgpr_start + 1) as u8,
                        SgprBinding::Heap(HeapBinding::Hi { field }),
                    ));
                }
                _ => {
                    maybe_emit_fssm_sgpr_diag(
                        diag_ctx,
                        "unsupported_shape",
                        &[],
                        real_sgpr_reads,
                        user_data,
                        root_sig,
                    );
                    return Err(ShaderBridgeError::Unsupported(
                        "NOBC FSSM user SGPR binding layout unavailable: unsupported parameter entry shape",
                    ));
                }
            }
        }
        Ok((root_block, bindings))
    } else {
        // Offline scanner fallback when no `NyrsRootSignature` is supplied:
        // synthesize one push-constant field per referenced user-data entry so
        // distinct `param_index` values never collide on `root_dword_offset`.
        // Runtime callers supply `root_sig = Some(..)` to recover typed
        // descriptor/table/heap shapes.
        let mut shapes = Vec::new();
        let mut bindings = Vec::new();
        for entry in user_data {
            if !entry_is_read(entry) {
                continue;
            }
            let field = shapes.len();
            shapes.push(RootShape::Constants(entry.dword_count));
            for i in 0..entry.dword_count {
                bindings.push((
                    (entry.sgpr_start + i) as u8,
                    SgprBinding::Constant { field, dword: i },
                ));
            }
        }
        let root_block = RootBlock::layout(&shapes, false)?;
        Ok((root_block, bindings))
    }
}

fn build_root_layout_and_bindings_table1(
    real_sgpr_reads: &BTreeSet<u8>,
    table1: &[FssmTable1Entry],
    root_sig: Option<&NyrsRootSignature>,
    diag_ctx: &FssmSgprDiagCtx<'_>,
) -> Result<(RootBlock, Vec<(u8, SgprBinding)>), ShaderBridgeError> {
    let mut covered = [false; FIRST_SPECIAL_SGPR as usize];
    let mut any_sgpr_entry = false;
    for &entry in table1 {
        if let Some((sgpr_start, dword_count)) = entry.sgpr_span() {
            any_sgpr_entry = true;
            let start = u32::from(sgpr_start);
            for sgpr in start..(start + dword_count) {
                covered[sgpr as usize] = true;
            }
        }
    }
    if !any_sgpr_entry {
        if crate::trace::d3d12_trace_enabled() && !SGPR_DIAG_DEDUPER.is_full(Some(diag_ctx.stage)) {
            let uncovered: Vec<u8> = real_sgpr_reads.iter().copied().collect();
            maybe_emit_fssm_sgpr_diag(
                diag_ctx,
                "missing_user_data",
                &uncovered,
                real_sgpr_reads,
                &[],
                root_sig,
            );
        }
        return Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM user SGPR binding layout unavailable: missing user-data table",
        ));
    }
    if real_sgpr_reads.iter().any(|&sgpr| !covered[sgpr as usize]) {
        if crate::trace::d3d12_trace_enabled() && !SGPR_DIAG_DEDUPER.is_full(Some(diag_ctx.stage)) {
            let uncovered: Vec<u8> = real_sgpr_reads
                .iter()
                .copied()
                .filter(|&sgpr| !covered[sgpr as usize])
                .collect();
            maybe_emit_fssm_sgpr_diag(
                diag_ctx,
                "uncovered_sgpr",
                &uncovered,
                real_sgpr_reads,
                &[],
                root_sig,
            );
        }
        return Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM user SGPR binding layout unavailable: uncovered SGPR read",
        ));
    }

    let entry_is_read = |entry: FssmTable1Entry| -> bool {
        let Some((sgpr_start, dword_count)) = entry.sgpr_span() else {
            return false;
        };
        let start = u32::from(sgpr_start);
        (start..(start + dword_count)).any(|sgpr| real_sgpr_reads.contains(&(sgpr as u8)))
    };

    if let Some(rs) = root_sig {
        let root_block = root_block_from_nyrs(rs)?;
        let mut bindings = Vec::new();
        for &entry in table1 {
            if !entry_is_read(entry) {
                continue;
            }
            match entry {
                FssmTable1Entry::StaticSampler { .. } => {}
                FssmTable1Entry::Constants {
                    root_dword_offset,
                    dword_count,
                    param_index,
                    sgpr_start,
                } => {
                    let Some(param) = rs.parameters.get(param_index as usize) else {
                        maybe_emit_fssm_sgpr_diag(
                            diag_ctx,
                            "param_oob",
                            &[],
                            real_sgpr_reads,
                            &[],
                            root_sig,
                        );
                        return Err(ShaderBridgeError::Unsupported(
                            "NOBC FSSM user SGPR binding layout unavailable: param_index out of bounds",
                        ));
                    };
                    let RootParamMeta::Constants {
                        dword_count: rs_dwords,
                        ..
                    } = param
                    else {
                        maybe_emit_fssm_sgpr_diag(
                            diag_ctx,
                            "unsupported_shape",
                            &[],
                            real_sgpr_reads,
                            &[],
                            root_sig,
                        );
                        return Err(ShaderBridgeError::Unsupported(
                            "NOBC FSSM user SGPR binding layout unavailable: unsupported parameter entry shape",
                        ));
                    };
                    if !root_dword_offset
                        .checked_add(dword_count)
                        .is_some_and(|end| end <= *rs_dwords)
                    {
                        maybe_emit_fssm_sgpr_diag(
                            diag_ctx,
                            "unsupported_shape",
                            &[],
                            real_sgpr_reads,
                            &[],
                            root_sig,
                        );
                        return Err(ShaderBridgeError::Unsupported(
                            "NOBC FSSM user SGPR binding layout unavailable: unsupported parameter entry shape",
                        ));
                    }
                    let field = param_index as usize;
                    for i in 0..dword_count {
                        bindings.push((
                            sgpr_start + i as u8,
                            SgprBinding::Constant {
                                field,
                                dword: root_dword_offset + i,
                            },
                        ));
                    }
                }
                FssmTable1Entry::Descriptor {
                    root_dword_offset,
                    dword_count,
                    param_index,
                    sgpr_start,
                } => {
                    let Some(param) = rs.parameters.get(param_index as usize) else {
                        maybe_emit_fssm_sgpr_diag(
                            diag_ctx,
                            "param_oob",
                            &[],
                            real_sgpr_reads,
                            &[],
                            root_sig,
                        );
                        return Err(ShaderBridgeError::Unsupported(
                            "NOBC FSSM user SGPR binding layout unavailable: param_index out of bounds",
                        ));
                    };
                    if !matches!(
                        param,
                        RootParamMeta::Cbv { .. }
                            | RootParamMeta::Srv { .. }
                            | RootParamMeta::Uav { .. }
                    ) || root_dword_offset != 0
                        || !matches!(dword_count, 2 | 4)
                    {
                        maybe_emit_fssm_sgpr_diag(
                            diag_ctx,
                            "unsupported_shape",
                            &[],
                            real_sgpr_reads,
                            &[],
                            root_sig,
                        );
                        return Err(ShaderBridgeError::Unsupported(
                            "NOBC FSSM user SGPR binding layout unavailable: unsupported parameter entry shape",
                        ));
                    }
                    let field = param_index as usize;
                    for i in 0..dword_count {
                        bindings.push((
                            sgpr_start + i as u8,
                            SgprBinding::Descriptor { field, dword: i },
                        ));
                    }
                }
                FssmTable1Entry::Table {
                    dword_count,
                    param_index,
                    sgpr_start,
                    ..
                } => {
                    let Some(param) = rs.parameters.get(param_index as usize) else {
                        maybe_emit_fssm_sgpr_diag(
                            diag_ctx,
                            "param_oob",
                            &[],
                            real_sgpr_reads,
                            &[],
                            root_sig,
                        );
                        return Err(ShaderBridgeError::Unsupported(
                            "NOBC FSSM user SGPR binding layout unavailable: param_index out of bounds",
                        ));
                    };
                    let RootParamMeta::Table { ranges, .. } = param else {
                        maybe_emit_fssm_sgpr_diag(
                            diag_ctx,
                            "unsupported_shape",
                            &[],
                            real_sgpr_reads,
                            &[],
                            root_sig,
                        );
                        return Err(ShaderBridgeError::Unsupported(
                            "NOBC FSSM user SGPR binding layout unavailable: unsupported parameter entry shape",
                        ));
                    };
                    if ranges.is_empty() {
                        maybe_emit_fssm_sgpr_diag(
                            diag_ctx,
                            "unsupported_shape",
                            &[],
                            real_sgpr_reads,
                            &[],
                            root_sig,
                        );
                        return Err(ShaderBridgeError::Unsupported(
                            "NOBC FSSM user SGPR binding layout unavailable: empty descriptor table",
                        ));
                    }
                    let all_samplers = ranges
                        .iter()
                        .all(|r| matches!(r.kind, DescriptorKind::Sampler));
                    let no_samplers = ranges
                        .iter()
                        .all(|r| !matches!(r.kind, DescriptorKind::Sampler));
                    if !all_samplers && !no_samplers {
                        maybe_emit_fssm_sgpr_diag(
                            diag_ctx,
                            "mixed_table_heap_kinds",
                            &[],
                            real_sgpr_reads,
                            &[],
                            root_sig,
                        );
                        return Err(ShaderBridgeError::Unsupported(
                            "NOBC FSSM Table 1 mixed descriptor-table heap kinds unsupported",
                        ));
                    }
                    // Architectural invariant: D3D12 lays out all ranges of a single
                    // `DescriptorTable` parameter contiguously in one heap starting at
                    // `start_slot` (`cmdlist.rs::record_root_table`). `VkHost::set_table_now`
                    // writes `range[0]`'s base address as the unclamped contiguous heap BDA
                    // (`heap_bda + start_slot * stride`), hardware GFX10.3 shaders receive
                    // that single contiguous base pointer in one SGPR (or SGPR pair) and
                    // index ranges `0..N` by positive byte offsets, and `nobc_fssm.rs` uses
                    // `EmitOptions::default()` (`readonly_resources: &[]`, since
                    // `emit_vertex_root_with`/`emit_fragment_root_with` supply defaults), so
                    // no per-range `ReadOnlyResource::TableRange` annotations are lost.
                    debug_assert!(EmitOptions::default().readonly_resources().is_empty());
                    let field = param_index as usize;
                    if dword_count == 1 {
                        bindings.push((sgpr_start, SgprBinding::TablePtr32 { field, range: 0 }));
                    } else {
                        bindings.push((sgpr_start, SgprBinding::TableLo { field, range: 0 }));
                        bindings.push((sgpr_start + 1, SgprBinding::TableHi { field, range: 0 }));
                    }
                }
                FssmTable1Entry::ResourceHeap {
                    dword_count,
                    hint_param,
                    sgpr_start,
                } => {
                    let Some(field) = resolve_heap_param(rs, hint_param, true) else {
                        maybe_emit_fssm_sgpr_diag(
                            diag_ctx,
                            "unsupported_shape",
                            &[],
                            real_sgpr_reads,
                            &[],
                            root_sig,
                        );
                        return Err(ShaderBridgeError::Unsupported(
                            "NOBC FSSM user SGPR binding layout unavailable: missing or ambiguous resource heap parameter",
                        ));
                    };
                    if dword_count == 1 {
                        bindings
                            .push((sgpr_start, SgprBinding::Heap(HeapBinding::Ptr32 { field })));
                    } else {
                        bindings.push((sgpr_start, SgprBinding::Heap(HeapBinding::Lo { field })));
                        bindings
                            .push((sgpr_start + 1, SgprBinding::Heap(HeapBinding::Hi { field })));
                    }
                }
                FssmTable1Entry::SamplerHeap {
                    dword_count,
                    hint_param,
                    sgpr_start,
                } => {
                    let Some(field) = resolve_heap_param(rs, hint_param, false) else {
                        maybe_emit_fssm_sgpr_diag(
                            diag_ctx,
                            "unsupported_shape",
                            &[],
                            real_sgpr_reads,
                            &[],
                            root_sig,
                        );
                        return Err(ShaderBridgeError::Unsupported(
                            "NOBC FSSM user SGPR binding layout unavailable: missing or ambiguous sampler heap parameter",
                        ));
                    };
                    if dword_count == 1 {
                        bindings
                            .push((sgpr_start, SgprBinding::Heap(HeapBinding::Ptr32 { field })));
                    } else {
                        bindings.push((sgpr_start, SgprBinding::Heap(HeapBinding::Lo { field })));
                        bindings
                            .push((sgpr_start + 1, SgprBinding::Heap(HeapBinding::Hi { field })));
                    }
                }
            }
        }
        Ok((root_block, bindings))
    } else {
        let mut shapes = Vec::new();
        let mut bindings = Vec::new();
        for &entry in table1 {
            if !entry_is_read(entry) {
                continue;
            }
            match entry {
                FssmTable1Entry::Descriptor {
                    dword_count,
                    sgpr_start,
                    ..
                } => {
                    let field = shapes.len();
                    shapes.push(RootShape::Descriptor);
                    for i in 0..dword_count {
                        bindings.push((
                            sgpr_start + i as u8,
                            SgprBinding::Descriptor { field, dword: i },
                        ));
                    }
                }
                _ => {
                    let Some((sgpr_start, dword_count)) = entry.sgpr_span() else {
                        continue;
                    };
                    let field = shapes.len();
                    shapes.push(RootShape::Constants(dword_count));
                    for i in 0..dword_count {
                        bindings.push((
                            sgpr_start + i as u8,
                            SgprBinding::Constant { field, dword: i },
                        ));
                    }
                }
            }
        }
        let root_block = RootBlock::layout(&shapes, false)?;
        Ok((root_block, bindings))
    }
}
