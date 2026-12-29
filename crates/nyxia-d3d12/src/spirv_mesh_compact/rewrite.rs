use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};

use super::analyze::{MsAnalysis, PsAnalysis, analyze_fragment_module, analyze_mesh_module};
use super::header::{mesh_output_memory_bytes, scan_mesh_header};
use super::{
    DECORATION_LOCATION, HEADER_WORDS, InterpQuals, MESH_OUTPUT_MEMORY_FLOOR_BYTES,
    OP_ACCESS_CHAIN, OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT, OP_CONSTANT, OP_COPY_OBJECT,
    OP_DECORATE, OP_ENTRY_POINT, OP_IN_BOUNDS_ACCESS_CHAIN, OP_LOAD, OP_NAME, OP_STORE,
    OP_TYPE_INT, OP_TYPE_POINTER, OP_VARIABLE, STORAGE_CLASS_INPUT, STORAGE_CLASS_OUTPUT, alloc_id,
    encode_word0, spirv_string_word_len,
};

#[derive(Clone, Copy, Debug)]
struct PackedLocation {
    /// `Location` number; the index in the packed list differs where one is pinned.
    location: u32,
    ms_quals: InterpQuals,
    ps_quals: InterpQuals,
}

/// Checks whether all 4 components `(loc, 0..4)` map identically to `(slot, 0..4)` of one
/// packed variable. `channel_map` values are `(index into the packed list, component)`.
fn whole_location_identity_target(
    channel_map: &HashMap<(u32, u32), (u32, u32)>,
    loc: u32,
) -> Option<u32> {
    let &(slot, 0) = channel_map.get(&(loc, 0))? else {
        return None;
    };
    for c in 1..4u32 {
        if channel_map.get(&(loc, c)).copied() != Some((slot, c)) {
            return None;
        }
    }
    Some(slot)
}

fn rewrite_mesh_module(
    words: &[u32],
    ms: &MsAnalysis,
    packed_locs: &[PackedLocation],
    channel_map: &HashMap<(u32, u32), (u32, u32)>,
) -> Option<Vec<u32>> {
    let min_next_id = ms.max_seen_id.checked_add(1)?;
    let mut next_id = words[3].max(min_next_id);

    let mut new_ms_vars = Vec::with_capacity(packed_locs.len());
    for _ in packed_locs {
        new_ms_vars.push(alloc_id(&mut next_id)?);
    }

    // Determine exactly which helper types and u32 constants are needed by rewritten stores.
    let mut need_ptr_out_arr = !packed_locs.is_empty();
    let mut need_ptr_out_v4 = false;
    let mut need_ptr_out_f32 = false;
    let mut needed_u32_consts = [false; 4];

    for &inst in &ms.insts[ms.first_function_idx..] {
        if inst.opcode != OP_STORE {
            continue;
        }
        let ops = inst.operands(words);
        let ptr = ops[0];
        if let Some(&ac) = ms.ac_v4.get(&ptr) {
            if whole_location_identity_target(channel_map, ac.loc).is_some() {
                need_ptr_out_v4 = true;
            } else {
                for lane in 0..4u32 {
                    if let Some(&(_, new_comp)) = channel_map.get(&(ac.loc, lane)) {
                        need_ptr_out_f32 = true;
                        needed_u32_consts[new_comp as usize] = true;
                    }
                }
            }
        } else if let Some(&ac) = ms.ac_f32.get(&ptr)
            && let Some(&(_, new_comp)) = channel_map.get(&(ac.loc, ac.comp))
        {
            need_ptr_out_f32 = true;
            needed_u32_consts[new_comp as usize] = true;
        }
    }

    let mut new_section9_words: Vec<u32> = Vec::new();

    // Ensure `u32` constants `0..4` for any needed component index.
    let mut u32_const_ids = [0u32; 4];
    let mut u32_ty = ms.u32_type_id;
    for comp in 0..4u32 {
        if !needed_u32_consts[comp as usize] {
            continue;
        }
        if let Some(&existing) = ms.u32_const_by_val.get(&comp) {
            u32_const_ids[comp as usize] = existing;
        } else {
            let ty = match u32_ty {
                Some(ty) => ty,
                None => {
                    let ty = alloc_id(&mut next_id)?;
                    new_section9_words.extend_from_slice(&[
                        encode_word0(4, OP_TYPE_INT),
                        ty,
                        32,
                        0,
                    ]);
                    u32_ty = Some(ty);
                    ty
                }
            };
            let cid = alloc_id(&mut next_id)?;
            new_section9_words.extend_from_slice(&[encode_word0(4, OP_CONSTANT), ty, cid, comp]);
            u32_const_ids[comp as usize] = cid;
        }
    }

    let mut ensure_out_ptr = |pointee: u32, needed: bool| -> Option<u32> {
        if !needed {
            return Some(0);
        }
        if let Some(&existing) = ms.undecorated_out_ptr_by_pointee.get(&pointee) {
            return Some(existing);
        }
        let pid = alloc_id(&mut next_id)?;
        new_section9_words.extend_from_slice(&[
            encode_word0(4, OP_TYPE_POINTER),
            pid,
            STORAGE_CLASS_OUTPUT,
            pointee,
        ]);
        Some(pid)
    };

    let ptr_out_f32 = ensure_out_ptr(ms.f32_ty, need_ptr_out_f32)?;
    let ptr_out_v4 = ensure_out_ptr(ms.v4f32_ty, need_ptr_out_v4)?;
    let ptr_out_arr = ensure_out_ptr(ms.arr_ty, need_ptr_out_arr)?;
    need_ptr_out_arr = need_ptr_out_arr && ptr_out_arr != 0;

    if need_ptr_out_arr {
        for &new_var in &new_ms_vars {
            new_section9_words.extend_from_slice(&[
                encode_word0(4, OP_VARIABLE),
                ptr_out_arr,
                new_var,
                STORAGE_CLASS_OUTPUT,
            ]);
        }
    }

    let mut removed_ids: HashSet<u32> =
        HashSet::with_capacity(ms.candidates_by_id.len() + ms.ac_v4.len() + ms.ac_f32.len());
    removed_ids.extend(ms.candidates_by_id.keys().copied());
    removed_ids.extend(ms.ac_v4.keys().copied());
    removed_ids.extend(ms.ac_f32.keys().copied());

    let mut out = Vec::with_capacity(words.len() + new_section9_words.len() + 64);
    out.extend_from_slice(&words[..HEADER_WORDS]);

    for (idx, &inst) in ms.insts[..ms.first_function_idx].iter().enumerate() {
        let ops = inst.operands(words);
        let mut emit_original = true;

        match inst.opcode {
            OP_ENTRY_POINT if idx == ms.mesh_entry_inst_idx => {
                let name_words = spirv_string_word_len(&ops[2..])?;
                let mut new_ops = Vec::with_capacity(ops.len() + new_ms_vars.len());
                new_ops.extend_from_slice(&ops[..2 + name_words]);
                for &id in &ops[2 + name_words..] {
                    if !ms.candidates_by_id.contains_key(&id) {
                        new_ops.push(id);
                    }
                }
                new_ops.extend_from_slice(&new_ms_vars);
                let wc = u32::try_from(new_ops.len().checked_add(1)?).ok()?;
                out.push(encode_word0(wc, OP_ENTRY_POINT));
                out.extend_from_slice(&new_ops);
                emit_original = false;
            }
            OP_NAME | OP_DECORATE => {
                if ops.first().is_some_and(|id| removed_ids.contains(id)) {
                    emit_original = false;
                }
            }
            OP_VARIABLE => {
                if ops
                    .get(1)
                    .is_some_and(|id| ms.candidates_by_id.contains_key(id))
                {
                    emit_original = false;
                }
            }
            _ => {}
        }

        if emit_original {
            out.extend_from_slice(&words[inst.start..inst.start + inst.len]);
        }

        if idx == ms.last_annotation_idx {
            for (packed, &new_var) in packed_locs.iter().zip(&new_ms_vars) {
                out.extend_from_slice(&[
                    encode_word0(4, OP_DECORATE),
                    new_var,
                    DECORATION_LOCATION,
                    packed.location,
                ]);
                packed.ms_quals.emit_decorations(new_var, &mut out);
            }
        }
    }

    out.extend_from_slice(&new_section9_words);

    for &inst in &ms.insts[ms.first_function_idx..] {
        let ops = inst.operands(words);
        match inst.opcode {
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN => {
                if ms.ac_v4.contains_key(&ops[1]) || ms.ac_f32.contains_key(&ops[1]) {
                    continue;
                }
                out.extend_from_slice(&words[inst.start..inst.start + inst.len]);
            }
            OP_STORE => {
                let ptr = ops[0];
                let obj = ops[1];
                if let Some(&ac) = ms.ac_v4.get(&ptr) {
                    if let Some(slot) = whole_location_identity_target(channel_map, ac.loc) {
                        let new_ptr = alloc_id(&mut next_id)?;
                        out.extend_from_slice(&[
                            encode_word0(5, OP_ACCESS_CHAIN),
                            ptr_out_v4,
                            new_ptr,
                            new_ms_vars[slot as usize],
                            ac.slot_id,
                        ]);
                        out.extend_from_slice(&[encode_word0(3, OP_STORE), new_ptr, obj]);
                    } else {
                        for lane in 0..4u32 {
                            if let Some(&(slot, new_comp)) = channel_map.get(&(ac.loc, lane)) {
                                let ext_id = alloc_id(&mut next_id)?;
                                let new_ptr = alloc_id(&mut next_id)?;
                                out.extend_from_slice(&[
                                    encode_word0(5, OP_COMPOSITE_EXTRACT),
                                    ms.f32_ty,
                                    ext_id,
                                    obj,
                                    lane,
                                ]);
                                out.extend_from_slice(&[
                                    encode_word0(6, OP_ACCESS_CHAIN),
                                    ptr_out_f32,
                                    new_ptr,
                                    new_ms_vars[slot as usize],
                                    ac.slot_id,
                                    u32_const_ids[new_comp as usize],
                                ]);
                                out.extend_from_slice(&[
                                    encode_word0(3, OP_STORE),
                                    new_ptr,
                                    ext_id,
                                ]);
                            }
                        }
                    }
                    continue;
                }
                if let Some(&ac) = ms.ac_f32.get(&ptr) {
                    if let Some(&(slot, new_comp)) = channel_map.get(&(ac.loc, ac.comp)) {
                        let new_ptr = alloc_id(&mut next_id)?;
                        out.extend_from_slice(&[
                            encode_word0(6, OP_ACCESS_CHAIN),
                            ptr_out_f32,
                            new_ptr,
                            new_ms_vars[slot as usize],
                            ac.slot_id,
                            u32_const_ids[new_comp as usize],
                        ]);
                        let wc = u32::try_from(ops.len().checked_add(1)?).ok()?;
                        out.push(encode_word0(wc, OP_STORE));
                        out.push(new_ptr);
                        out.push(obj);
                        out.extend_from_slice(&ops[2..]);
                    }
                    continue;
                }
                out.extend_from_slice(&words[inst.start..inst.start + inst.len]);
            }
            _ => {
                out.extend_from_slice(&words[inst.start..inst.start + inst.len]);
            }
        }
    }

    out[3] = next_id;
    Some(out)
}

fn rewrite_fragment_module<'b>(
    words: &'b [u32],
    ps: &PsAnalysis,
    packed_locs: &[PackedLocation],
    channel_map: &HashMap<(u32, u32), (u32, u32)>,
) -> Option<Cow<'b, [u32]>> {
    // If PS has no candidate `Location` inputs (e.g., `ps_absent` or depth-only fragment shader),
    // there can be no live packed locations either, so `ps_words` needs no changes.
    if ps.candidates_by_loc.is_empty() {
        debug_assert!(packed_locs.is_empty());
        return Some(Cow::Borrowed(words));
    }

    let last_annotation_idx = ps.last_annotation_idx?;
    let f32_ty = ps.f32_ty?;
    let v4f32_ty = ps.v4f32_ty?;

    let min_next_id = ps.max_seen_id.checked_add(1)?;
    let mut next_id = words[3].max(min_next_id);

    let mut new_ps_vars = Vec::with_capacity(packed_locs.len());
    for _ in packed_locs {
        new_ps_vars.push(alloc_id(&mut next_id)?);
    }

    // Check whether any rewritten load requires `0.0f` for an unwritten/dead lane.
    let mut need_f32_zero = false;
    for &inst in &ps.insts[ps.first_function_idx..] {
        if inst.opcode != OP_LOAD {
            continue;
        }
        let ops = inst.operands(words);
        let ptr = ops[2];
        if let Some(&cand) = ps.candidates_by_id.get(&ptr) {
            if (0..4u32).any(|lane| !channel_map.contains_key(&(cand.loc, lane))) {
                need_f32_zero = true;
                break;
            }
        } else if let Some(&ac) = ps.ac_f32.get(&ptr)
            && !channel_map.contains_key(&(ac.loc, ac.comp))
        {
            need_f32_zero = true;
            break;
        }
    }

    let mut new_section9_words: Vec<u32> = Vec::new();
    let f32_zero = if need_f32_zero {
        match ps.f32_zero_id {
            Some(id) => id,
            None => {
                let id = alloc_id(&mut next_id)?;
                new_section9_words.extend_from_slice(&[
                    encode_word0(4, OP_CONSTANT),
                    f32_ty,
                    id,
                    0,
                ]);
                id
            }
        }
    } else {
        0
    };

    if !packed_locs.is_empty() {
        let ptr_in_v4 = match ps.undecorated_in_v4_ptr {
            Some(pid) => pid,
            None => {
                let pid = alloc_id(&mut next_id)?;
                new_section9_words.extend_from_slice(&[
                    encode_word0(4, OP_TYPE_POINTER),
                    pid,
                    STORAGE_CLASS_INPUT,
                    v4f32_ty,
                ]);
                pid
            }
        };
        for &new_var in &new_ps_vars {
            new_section9_words.extend_from_slice(&[
                encode_word0(4, OP_VARIABLE),
                ptr_in_v4,
                new_var,
                STORAGE_CLASS_INPUT,
            ]);
        }
    }

    let mut removed_ids: HashSet<u32> =
        HashSet::with_capacity(ps.candidates_by_id.len() + ps.ac_f32.len());
    removed_ids.extend(ps.candidates_by_id.keys().copied());
    removed_ids.extend(ps.ac_f32.keys().copied());

    let mut out = Vec::with_capacity(words.len() + new_section9_words.len() + 64);
    out.extend_from_slice(&words[..HEADER_WORDS]);

    for (idx, &inst) in ps.insts[..ps.first_function_idx].iter().enumerate() {
        let ops = inst.operands(words);
        let mut emit_original = true;

        match inst.opcode {
            OP_ENTRY_POINT if idx == ps.frag_entry_inst_idx => {
                let name_words = spirv_string_word_len(&ops[2..])?;
                let mut new_ops = Vec::with_capacity(ops.len() + new_ps_vars.len());
                new_ops.extend_from_slice(&ops[..2 + name_words]);
                for &id in &ops[2 + name_words..] {
                    if !ps.candidates_by_id.contains_key(&id) {
                        new_ops.push(id);
                    }
                }
                new_ops.extend_from_slice(&new_ps_vars);
                let wc = u32::try_from(new_ops.len().checked_add(1)?).ok()?;
                out.push(encode_word0(wc, OP_ENTRY_POINT));
                out.extend_from_slice(&new_ops);
                emit_original = false;
            }
            OP_NAME | OP_DECORATE => {
                if ops.first().is_some_and(|id| removed_ids.contains(id)) {
                    emit_original = false;
                }
            }
            OP_VARIABLE => {
                if ops
                    .get(1)
                    .is_some_and(|id| ps.candidates_by_id.contains_key(id))
                {
                    emit_original = false;
                }
            }
            _ => {}
        }

        if emit_original {
            out.extend_from_slice(&words[inst.start..inst.start + inst.len]);
        }

        if idx == last_annotation_idx {
            for (packed, &new_var) in packed_locs.iter().zip(&new_ps_vars) {
                out.extend_from_slice(&[
                    encode_word0(4, OP_DECORATE),
                    new_var,
                    DECORATION_LOCATION,
                    packed.location,
                ]);
                packed.ps_quals.emit_decorations(new_var, &mut out);
            }
        }
    }

    out.extend_from_slice(&new_section9_words);

    for &inst in &ps.insts[ps.first_function_idx..] {
        let ops = inst.operands(words);
        match inst.opcode {
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN => {
                if ps.ac_f32.contains_key(&ops[1]) {
                    continue;
                }
                out.extend_from_slice(&words[inst.start..inst.start + inst.len]);
            }
            OP_LOAD => {
                let res_id = ops[1];
                let ptr = ops[2];
                if let Some(&cand) = ps.candidates_by_id.get(&ptr) {
                    if let Some(slot) = whole_location_identity_target(channel_map, cand.loc) {
                        out.extend_from_slice(&[
                            encode_word0(4, OP_LOAD),
                            v4f32_ty,
                            res_id,
                            new_ps_vars[slot as usize],
                        ]);
                    } else {
                        // Load each referenced new location at most once per `OpLoad` site.
                        let mut loaded_new_vars: HashMap<u32, u32> = HashMap::new();
                        let mut comps = [f32_zero; 4];
                        for lane in 0..4u32 {
                            if let Some(&(slot, new_comp)) = channel_map.get(&(cand.loc, lane)) {
                                let loaded_vec = match loaded_new_vars.get(&slot) {
                                    Some(&id) => id,
                                    None => {
                                        let id = alloc_id(&mut next_id)?;
                                        out.extend_from_slice(&[
                                            encode_word0(4, OP_LOAD),
                                            v4f32_ty,
                                            id,
                                            new_ps_vars[slot as usize],
                                        ]);
                                        loaded_new_vars.insert(slot, id);
                                        id
                                    }
                                };
                                let ext_id = alloc_id(&mut next_id)?;
                                out.extend_from_slice(&[
                                    encode_word0(5, OP_COMPOSITE_EXTRACT),
                                    f32_ty,
                                    ext_id,
                                    loaded_vec,
                                    new_comp,
                                ]);
                                comps[lane as usize] = ext_id;
                            }
                        }
                        out.extend_from_slice(&[
                            encode_word0(7, OP_COMPOSITE_CONSTRUCT),
                            v4f32_ty,
                            res_id,
                            comps[0],
                            comps[1],
                            comps[2],
                            comps[3],
                        ]);
                    }
                    continue;
                }
                if let Some(&ac) = ps.ac_f32.get(&ptr) {
                    if let Some(&(slot, new_comp)) = channel_map.get(&(ac.loc, ac.comp)) {
                        let loaded_vec = alloc_id(&mut next_id)?;
                        out.extend_from_slice(&[
                            encode_word0(4, OP_LOAD),
                            v4f32_ty,
                            loaded_vec,
                            new_ps_vars[slot as usize],
                        ]);
                        out.extend_from_slice(&[
                            encode_word0(5, OP_COMPOSITE_EXTRACT),
                            f32_ty,
                            res_id,
                            loaded_vec,
                            new_comp,
                        ]);
                    } else {
                        out.extend_from_slice(&[
                            encode_word0(4, OP_COPY_OBJECT),
                            f32_ty,
                            res_id,
                            f32_zero,
                        ]);
                    }
                    continue;
                }
                out.extend_from_slice(&words[inst.start..inst.start + inst.len]);
            }
            _ => {
                out.extend_from_slice(&words[inst.start..inst.start + inst.len]);
            }
        }
    }

    out[3] = next_id;
    Some(Cow::Owned(out))
}

/// Compact dead and sparsely-written per-vertex `Location` channels across a paired `MeshEXT` +
/// `Fragment` SPIR-V module pair whenever the mesh stage's declared output memory exceeds
/// [`MESH_OUTPUT_MEMORY_FLOOR_BYTES`] (32,768 bytes).
///
/// Returns `(Cow::Borrowed(ms_words), Cow::Borrowed(ps_words))` whenever:
/// - `ms_words`'s output memory is already `<= 32,768` bytes (fast path),
/// - either module is malformed or uses an unrecognized interface/access shape (fail-closed), or
/// - compaction would not strictly reduce the `Location` count or would still exceed `32,768` B.
pub(crate) fn compact_mesh_fragment_interface<'a, 'b>(
    ms_words: &'a [u32],
    ps_words: &'b [u32],
    ps_absent: bool,
) -> (Cow<'a, [u32]>, Cow<'b, [u32]>) {
    // Fast path: scan MS header/declarations only; bail borrowed if already within 32 KiB.
    let Some(ms_scan) = scan_mesh_header(ms_words) else {
        return (Cow::Borrowed(ms_words), Cow::Borrowed(ps_words));
    };
    if ms_scan.output_memory_bytes <= MESH_OUTPUT_MEMORY_FLOOR_BYTES {
        return (Cow::Borrowed(ms_words), Cow::Borrowed(ps_words));
    }

    // Fail-closed paired analysis of both modules. The fragment stage says which `Location`s
    // are pinned, so it comes first.
    let Some(ps) = analyze_fragment_module(ps_words, ps_absent) else {
        return (Cow::Borrowed(ms_words), Cow::Borrowed(ps_words));
    };
    let Some(ms) = analyze_mesh_module(ms_words, ms_scan, &ps.pinned) else {
        return (Cow::Borrowed(ms_words), Cow::Borrowed(ps_words));
    };

    // Group live `(old_loc, comp)` channels strictly by equal `(ms_quals, ps_quals)` tuple.
    let mut groups: BTreeMap<(InterpQuals, InterpQuals), Vec<(u32, u32)>> = BTreeMap::new();
    for (&loc, ms_var) in &ms.candidates_by_loc {
        let ms_mask = ms.write_mask_by_loc.get(&loc).copied().unwrap_or(0);
        let Some(ps_var) = ps.candidates_by_loc.get(&loc) else {
            continue;
        };
        let ps_mask = ps.read_mask_by_loc.get(&loc).copied().unwrap_or(0);
        let live_mask = ms_mask & ps_mask;
        if live_mask == 0 {
            continue;
        }
        let bucket = groups.entry((ms_var.quals, ps_var.quals)).or_default();
        for comp in 0..4u32 {
            if (live_mask >> comp) & 1 != 0 {
                bucket.push((loc, comp));
            }
        }
    }

    let mut packed_locs: Vec<PackedLocation> = Vec::new();
    let mut channel_map: HashMap<(u32, u32), (u32, u32)> = HashMap::new();
    // Packed variables take the `Location` numbers that no `PerVertexKHR` input uses, in order.
    let mut free_locations = (0u32..).filter(|loc| !ps.pinned.contains(loc));
    for ((ms_quals, ps_quals), channels) in groups {
        for chunk in channels.chunks(4) {
            let slot = packed_locs.len() as u32;
            let Some(location) = free_locations.next() else {
                return (Cow::Borrowed(ms_words), Cow::Borrowed(ps_words));
            };
            packed_locs.push(PackedLocation {
                location,
                ms_quals,
                ps_quals,
            });
            for (new_comp, &(old_loc, old_comp)) in chunk.iter().enumerate() {
                channel_map.insert((old_loc, old_comp), (slot, new_comp as u32));
            }
        }
    }

    let old_locations_count = ms.candidates_by_loc.len() as u32;
    let new_locations_count = packed_locs.len() as u32;
    if new_locations_count >= old_locations_count {
        return (Cow::Borrowed(ms_words), Cow::Borrowed(ps_words));
    }

    let Some(new_ms) = rewrite_mesh_module(ms_words, &ms, &packed_locs, &channel_map) else {
        return (Cow::Borrowed(ms_words), Cow::Borrowed(ps_words));
    };
    // The host's own formula, over the module that it would get.
    if mesh_output_memory_bytes(&new_ms).is_none_or(|bytes| bytes > MESH_OUTPUT_MEMORY_FLOOR_BYTES)
    {
        return (Cow::Borrowed(ms_words), Cow::Borrowed(ps_words));
    }
    let Some(new_ps) = rewrite_fragment_module(ps_words, &ps, &packed_locs, &channel_map) else {
        return (Cow::Borrowed(ms_words), Cow::Borrowed(ps_words));
    };

    (Cow::Owned(new_ms), new_ps)
}
