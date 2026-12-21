use std::collections::HashMap;

use crate::dxil::DxilProgramHeader;
use crate::dxil::ir::*;
use crate::shader::ShaderBridgeError;

use super::parser::BitcodeParser;

impl BitcodeParser<'_> {
    pub(super) fn finalize(
        self,
        header: DxilProgramHeader,
    ) -> Result<DxilModule, ShaderBridgeError> {
        let BitcodeParser {
            stack,
            types,
            global_consts,
            global_vars,
            global_var_metas,
            aliases,
            global_val_types,
            value_names,
            mut functions,
            func_bodies_parsed,
            metadata_items,
            named_metadata,
            ..
        } = self;

        if !stack.is_empty() {
            return Err(ShaderBridgeError::Malformed("unclosed bitcode block"));
        }

        // Decode dx.resources metadata
        let mut resources = Vec::new();
        let get_md_int = |md_idx: Option<usize>| -> Option<u32> {
            let idx = md_idx?;
            if let Some(MetadataItem::Value(vid)) = metadata_items.get(idx) {
                if let Some(LlvmConst::Int(_, v)) = global_consts.get(vid) {
                    return Some(*v as u32);
                }
            }
            None
        };
        let get_md_str = |md_idx: Option<usize>| -> Option<String> {
            let idx = md_idx?;
            if let Some(MetadataItem::String(s)) = metadata_items.get(idx) {
                return Some(s.clone());
            }
            None
        };

        if let Some(res_roots) = named_metadata.get("dx.resources") {
            if let Some(&root_id) = res_roots.first() {
                if let Some(MetadataItem::Node(classes)) = metadata_items.get(root_id) {
                    for (class_idx, list_md) in classes.iter().enumerate().take(4) {
                        if let Some(list_id) = list_md {
                            if let Some(MetadataItem::Node(entries)) = metadata_items.get(*list_id)
                            {
                                for entry_md in entries.iter().flatten() {
                                    if let Some(MetadataItem::Node(fields)) =
                                        metadata_items.get(*entry_md)
                                    {
                                        let range_id =
                                            get_md_int(fields.first().copied().flatten())
                                                .unwrap_or(0);
                                        let name = get_md_str(fields.get(2).copied().flatten())
                                            .unwrap_or_default();
                                        let space = get_md_int(fields.get(3).copied().flatten())
                                            .unwrap_or(0);
                                        let register = get_md_int(fields.get(4).copied().flatten())
                                            .unwrap_or(0);
                                        let count = get_md_int(fields.get(5).copied().flatten())
                                            .unwrap_or(1);
                                        let kind = get_md_int(fields.get(6).copied().flatten())
                                            .unwrap_or(0);
                                        let mut stride = 0u32;
                                        if kind == 12 {
                                            let tv_idx = if class_idx == 1 { 10 } else { 8 };
                                            if let Some(Some(tv_md)) = fields.get(tv_idx) {
                                                if let Some(MetadataItem::Node(tv)) =
                                                    metadata_items.get(*tv_md)
                                                {
                                                    let mut ti = 0;
                                                    while ti + 1 < tv.len() {
                                                        if get_md_int(tv[ti]) == Some(1) {
                                                            stride =
                                                                get_md_int(tv[ti + 1]).unwrap_or(0);
                                                            break;
                                                        }
                                                        ti += 2;
                                                    }
                                                }
                                            }
                                        }
                                        resources.push(DxilResourceBinding {
                                            class: class_idx as u8,
                                            range_id,
                                            space,
                                            register,
                                            count,
                                            kind,
                                            stride,
                                            name,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Decode dx.entryPoints threadgroup size
        let mut thread_group = [1u32, 1, 1];
        let mut entry_func_val: Option<usize> = None;
        if let Some(ep_roots) = named_metadata.get("dx.entryPoints") {
            if let Some(&ep_id) = ep_roots.first() {
                if let Some(MetadataItem::Node(fields)) = metadata_items.get(ep_id) {
                    if let Some(Some(fn_md)) = fields.first() {
                        if let Some(MetadataItem::Value(vid)) = metadata_items.get(*fn_md) {
                            entry_func_val = Some(*vid);
                        }
                    }
                    if let Some(Some(props_id)) = fields.get(4) {
                        if let Some(MetadataItem::Node(props)) = metadata_items.get(*props_id) {
                            let mut i = 0;
                            while i + 1 < props.len() {
                                if get_md_int(props[i]) == Some(4) {
                                    if let Some(tg_id) = props[i + 1] {
                                        if let Some(MetadataItem::Node(dims)) =
                                            metadata_items.get(tg_id)
                                        {
                                            for (d, md) in dims.iter().enumerate().take(3) {
                                                if let Some(v) = get_md_int(*md) {
                                                    thread_group[d] = v.max(1);
                                                }
                                            }
                                        }
                                    }
                                }
                                i += 2;
                            }
                        }
                    }
                }
            }
        }

        let global_value_count = global_val_types.len();
        for (idx, f) in functions.iter_mut().enumerate() {
            if f.name.is_none() {
                f.name = value_names.get(&f.val_id).cloned();
            }
            if !f.is_proto {
                if !func_bodies_parsed.get(idx).copied().unwrap_or(false) || f.blocks.is_empty() {
                    return Err(ShaderBridgeError::Malformed(
                        "DXIL defined function missing body block",
                    ));
                }
            } else if f.val_types.is_empty() {
                let params = match types.get(f.ty_id) {
                    Some(LlvmType::Function { params, .. }) => params.as_slice(),
                    _ => {
                        return Err(ShaderBridgeError::Malformed(
                            "DXIL function type is invalid",
                        ));
                    }
                };
                f.val_types = global_val_types.clone();
                for &p in params {
                    f.val_types.push(p);
                }
            }
        }
        let mut function_by_val: HashMap<usize, usize> = HashMap::new();
        for (idx, f) in functions.iter().enumerate() {
            function_by_val.insert(f.val_id, idx);
        }
        let entry_val = match entry_func_val {
            Some(ev) => function_by_val.contains_key(&ev).then_some(ev),
            None => functions.iter().find(|f| !f.is_proto).map(|f| f.val_id),
        };

        Ok(DxilModule {
            header,
            thread_group,
            resources,
            types,
            global_consts,
            global_vars,
            global_var_metas,
            aliases,
            value_names,
            global_value_count,
            functions,
            function_by_val,
            entry_val,
        })
    }
}
