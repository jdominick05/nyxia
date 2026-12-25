use std::collections::HashMap;

/// Compare a SPIR-V NUL-terminated UTF-8 literal string packed in little-endian `u32` words
/// against `expected` without allocating. Returns `None` if no NUL terminator exists in `words`.
fn spirv_literal_string_eq(words: &[u32], expected: &str) -> Option<bool> {
    let expected = expected.as_bytes();
    let mut pos = 0usize;
    let mut matched = true;
    for &word in words {
        for byte in word.to_le_bytes() {
            if byte == 0 {
                return Some(matched && pos == expected.len());
            }
            if pos >= expected.len() || expected[pos] != byte {
                matched = false;
            }
            pos += 1;
        }
    }
    None
}

/// Decode a SPIR-V NUL-terminated UTF-8 literal string packed in little-endian `u32` words.
pub(super) fn decode_spirv_literal_string(words: &[u32]) -> Option<String> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &word in words {
        for byte in word.to_le_bytes() {
            if byte == 0 {
                return String::from_utf8(bytes).ok();
            }
            bytes.push(byte);
        }
    }
    None
}

pub(super) struct SpirvFuncInst {
    pub(super) opcode: u32,
    pub(super) start: usize,
    pub(super) len: usize,
}

impl SpirvFuncInst {
    #[inline]
    pub(super) fn ops<'a>(&self, words: &'a [u32]) -> &'a [u32] {
        &words[self.start + 1..self.start + self.len]
    }
}

pub(super) struct SpirvFunc {
    pub(super) id: u32,
    pub(super) return_type: u32,
    pub(super) func_control: u32,
    /// `(type_id, param_id)` pairs from `OpFunctionParameter`.
    pub(super) params: Vec<(u32, u32)>,
    pub(super) insts: Vec<SpirvFuncInst>,
}

pub(super) struct ParsedSpirvModule {
    pub(super) main_entries: Vec<(u32, u32)>, // (exec_model, entry_id)
    pub(super) local_sizes: Vec<(u32, [u32; 3])>,
    pub(super) local_size_ids: Vec<(u32, [u32; 3])>,
    pub(super) bool_types: std::collections::HashSet<u32>,
    pub(super) int_types: HashMap<u32, (u32, u32)>,
    pub(super) int32_types: HashMap<u32, u32>,
    pub(super) int64_types: HashMap<u32, u32>,
    pub(super) float_types: HashMap<u32, u32>,
    pub(super) float32_types: std::collections::HashSet<u32>,
    pub(super) vec_types: HashMap<u32, (u32, u32)>,
    pub(super) struct_members: HashMap<u32, Vec<u32>>,
    pub(super) member_offsets: HashMap<(u32, u32), u32>,
    pub(super) array_strides: HashMap<u32, u32>,
    pub(super) ptr_types: HashMap<u32, (u32, u32)>,
    pub(super) psb_ptr_types: std::collections::HashSet<u32>,
    pub(super) pc_vars: HashMap<u32, u32>,
    pub(super) const_u32_words: HashMap<u32, (u32, u32)>,
    pub(super) const_u64_words: HashMap<u32, (u32, u64)>,
    pub(super) const_ids: std::collections::HashSet<u32>,
    pub(super) const_zero_ids: std::collections::HashSet<u32>,
    pub(super) const_true_ids: std::collections::HashSet<u32>,
    pub(super) const_false_ids: std::collections::HashSet<u32>,
    pub(super) undef_ids: std::collections::HashSet<u32>,
    /// Debug names from `OpName`, used solely by the FSSM rewriter to locate Gantry's default
    /// `gantry_bvh_translate_va` hook (never consulted by structural verifiers).
    pub(super) op_names: HashMap<u32, String>,
    pub(super) funcs: Vec<SpirvFunc>,
}

pub(super) fn parse_spirv_module_for_meta(words: &[u32]) -> Option<ParsedSpirvModule> {
    const SPIRV_MAGIC: u32 = 0x0723_0203;
    const SPIRV_HEADER_WORDS: usize = 5;
    const OP_UNDEF: u32 = 1;
    const OP_NAME: u32 = 5;
    const OP_ENTRY_POINT: u32 = 15;
    const OP_EXECUTION_MODE: u32 = 16;
    const OP_TYPE_BOOL: u32 = 20;
    const OP_TYPE_INT: u32 = 21;
    const OP_TYPE_FLOAT: u32 = 22;
    const OP_TYPE_VECTOR: u32 = 23;
    const OP_TYPE_STRUCT: u32 = 30;
    const OP_TYPE_POINTER: u32 = 32;
    const OP_TYPE_FORWARD_POINTER: u32 = 39;
    const OP_CONSTANT_TRUE: u32 = 41;
    const OP_CONSTANT_FALSE: u32 = 42;
    const OP_CONSTANT: u32 = 43;
    const OP_CONSTANT_COMPOSITE: u32 = 44;
    const OP_CONSTANT_NULL: u32 = 46;
    const OP_SPEC_CONSTANT_TRUE: u32 = 48;
    const OP_SPEC_CONSTANT_FALSE: u32 = 49;
    const OP_SPEC_CONSTANT: u32 = 50;
    const OP_SPEC_CONSTANT_COMPOSITE: u32 = 51;
    const OP_SPEC_CONSTANT_OP: u32 = 52;
    const OP_FUNCTION: u32 = 54;
    const OP_FUNCTION_PARAMETER: u32 = 55;
    const OP_FUNCTION_END: u32 = 56;
    const OP_VARIABLE: u32 = 59;
    const OP_DECORATE: u32 = 71;
    const OP_MEMBER_DECORATE: u32 = 72;
    const OP_EXECUTION_MODE_ID: u32 = 331;
    const DECORATION_ARRAY_STRIDE: u32 = 6;
    const DECORATION_OFFSET: u32 = 35;
    const EXEC_MODE_LOCAL_SIZE: u32 = 17;
    const EXEC_MODE_LOCAL_SIZE_ID: u32 = 38;
    const STORAGE_CLASS_PUSH_CONSTANT: u32 = 9;
    const STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

    if words.len() < SPIRV_HEADER_WORDS || words[0] != SPIRV_MAGIC {
        return None;
    }

    let mut in_functions = false;
    let mut main_entries: Vec<(u32, u32)> = Vec::new();
    let mut local_sizes: Vec<(u32, [u32; 3])> = Vec::new();
    let mut local_size_ids: Vec<(u32, [u32; 3])> = Vec::new();
    let mut bool_types: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut int_types: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut int32_types: HashMap<u32, u32> = HashMap::new();
    let mut int64_types: HashMap<u32, u32> = HashMap::new();
    let mut float_types: HashMap<u32, u32> = HashMap::new();
    let mut float32_types: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut vec_types: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut struct_members: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut member_offsets: HashMap<(u32, u32), u32> = HashMap::new();
    let mut array_strides: HashMap<u32, u32> = HashMap::new();
    let mut ptr_types: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut psb_ptr_types: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut pc_vars: HashMap<u32, u32> = HashMap::new();
    let mut const_u32_words: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut const_u64_words: HashMap<u32, (u32, u64)> = HashMap::new();
    let mut const_ids: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut const_zero_ids: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut const_true_ids: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut const_false_ids: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut undef_ids: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut op_names: HashMap<u32, String> = HashMap::new();
    let mut funcs: Vec<SpirvFunc> = Vec::new();
    let mut cur_func: Option<SpirvFunc> = None;

    let mut at = SPIRV_HEADER_WORDS;
    while at < words.len() {
        let header = words[at];
        let wc = (header >> 16) as usize;
        let opcode = header & 0xFFFF;
        let end = at.checked_add(wc)?;
        if wc == 0 || end > words.len() {
            return None;
        }
        let ops = &words[at + 1..end];
        if opcode == OP_FUNCTION {
            if cur_func.is_some() || ops.len() < 4 {
                return None;
            }
            in_functions = true;
            cur_func = Some(SpirvFunc {
                id: ops[1],
                return_type: ops[0],
                func_control: ops[2],
                params: Vec::new(),
                insts: Vec::new(),
            });
        } else if opcode == OP_FUNCTION_END {
            let f = cur_func.take()?;
            funcs.push(f);
        } else if let Some(ref mut f) = cur_func {
            if opcode == OP_FUNCTION_PARAMETER {
                if ops.len() < 2 {
                    return None;
                }
                f.params.push((ops[0], ops[1]));
            } else {
                f.insts.push(SpirvFuncInst {
                    opcode,
                    start: at,
                    len: wc,
                });
            }
        } else if !in_functions {
            match opcode {
                OP_NAME => {
                    if ops.len() >= 2
                        && let Some(name) = decode_spirv_literal_string(&ops[1..])
                    {
                        op_names.insert(ops[0], name);
                    }
                }
                OP_ENTRY_POINT => {
                    if ops.len() < 3 {
                        return None;
                    }
                    let is_main = spirv_literal_string_eq(&ops[2..], "main")?;
                    if is_main {
                        main_entries.push((ops[0], ops[1]));
                    }
                }
                OP_EXECUTION_MODE => {
                    if ops.len() < 2 {
                        return None;
                    }
                    if ops[1] == EXEC_MODE_LOCAL_SIZE {
                        if ops.len() != 5 {
                            return None;
                        }
                        local_sizes.push((ops[0], [ops[2], ops[3], ops[4]]));
                    }
                }
                OP_EXECUTION_MODE_ID => {
                    if ops.len() < 2 {
                        return None;
                    }
                    if ops[1] == EXEC_MODE_LOCAL_SIZE_ID {
                        if ops.len() != 5 {
                            return None;
                        }
                        local_size_ids.push((ops[0], [ops[2], ops[3], ops[4]]));
                    }
                }
                OP_DECORATE => {
                    if ops.len() == 3 && ops[1] == DECORATION_ARRAY_STRIDE {
                        array_strides.insert(ops[0], ops[2]);
                    }
                }
                OP_MEMBER_DECORATE => {
                    if ops.len() == 4 && ops[2] == DECORATION_OFFSET {
                        member_offsets.insert((ops[0], ops[1]), ops[3]);
                    }
                }
                OP_TYPE_BOOL => {
                    if ops.len() == 1 {
                        bool_types.insert(ops[0]);
                    }
                }
                OP_TYPE_INT => {
                    if ops.len() == 3 && (ops[2] == 0 || ops[2] == 1) {
                        int_types.insert(ops[0], (ops[1], ops[2]));
                        if ops[1] == 32 {
                            int32_types.insert(ops[0], ops[2]);
                        } else if ops[1] == 64 {
                            int64_types.insert(ops[0], ops[2]);
                        }
                    }
                }
                OP_TYPE_FLOAT => {
                    if ops.len() == 2 {
                        float_types.insert(ops[0], ops[1]);
                        if ops[1] == 32 {
                            float32_types.insert(ops[0]);
                        }
                    }
                }
                OP_TYPE_VECTOR => {
                    if ops.len() == 3 {
                        vec_types.insert(ops[0], (ops[1], ops[2]));
                    }
                }
                OP_TYPE_STRUCT => {
                    if !ops.is_empty() {
                        struct_members.insert(ops[0], ops[1..].to_vec());
                    }
                }
                OP_TYPE_POINTER => {
                    if ops.len() == 3 {
                        ptr_types.insert(ops[0], (ops[1], ops[2]));
                        if ops[1] == STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER {
                            psb_ptr_types.insert(ops[0]);
                        }
                    }
                }
                OP_TYPE_FORWARD_POINTER => {
                    if ops.len() == 2 && ops[1] == STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER {
                        psb_ptr_types.insert(ops[0]);
                    }
                }
                OP_UNDEF => {
                    if ops.len() == 2 {
                        undef_ids.insert(ops[1]);
                    }
                }
                OP_CONSTANT => {
                    if ops.len() >= 2 {
                        const_ids.insert(ops[1]);
                    }
                    if ops.len() >= 3 && ops[2..].iter().all(|&w| w == 0) {
                        const_zero_ids.insert(ops[1]);
                    }
                    if ops.len() == 3 {
                        const_u32_words.insert(ops[1], (ops[0], ops[2]));
                    } else if ops.len() == 4 {
                        let v = u64::from(ops[2]) | (u64::from(ops[3]) << 32);
                        const_u64_words.insert(ops[1], (ops[0], v));
                    }
                }
                OP_CONSTANT_NULL => {
                    if ops.len() == 2 {
                        const_ids.insert(ops[1]);
                        const_zero_ids.insert(ops[1]);
                        if int32_types.contains_key(&ops[0]) {
                            const_u32_words.insert(ops[1], (ops[0], 0));
                        } else if int64_types.contains_key(&ops[0]) {
                            const_u64_words.insert(ops[1], (ops[0], 0));
                        }
                    }
                }
                OP_CONSTANT_COMPOSITE => {
                    if ops.len() >= 2 {
                        const_ids.insert(ops[1]);
                    }
                    if ops.len() >= 3 && ops[2..].iter().all(|id| const_zero_ids.contains(id)) {
                        const_zero_ids.insert(ops[1]);
                    }
                }
                OP_CONSTANT_TRUE => {
                    if ops.len() >= 2 {
                        const_ids.insert(ops[1]);
                        const_true_ids.insert(ops[1]);
                    }
                }
                OP_CONSTANT_FALSE => {
                    if ops.len() >= 2 {
                        const_ids.insert(ops[1]);
                        const_false_ids.insert(ops[1]);
                    }
                }
                OP_SPEC_CONSTANT_TRUE
                | OP_SPEC_CONSTANT_FALSE
                | OP_SPEC_CONSTANT
                | OP_SPEC_CONSTANT_COMPOSITE
                | OP_SPEC_CONSTANT_OP => {
                    if ops.len() >= 2 {
                        const_ids.insert(ops[1]);
                    }
                }
                OP_VARIABLE => {
                    if ops.len() >= 3
                        && ops[2] == STORAGE_CLASS_PUSH_CONSTANT
                        && let Some(&(sc, pointee)) = ptr_types.get(&ops[0])
                        && sc == STORAGE_CLASS_PUSH_CONSTANT
                    {
                        pc_vars.insert(ops[1], pointee);
                    }
                }
                _ => {}
            }
        }
        at = end;
    }

    if cur_func.is_some() {
        return None;
    }

    Some(ParsedSpirvModule {
        main_entries,
        local_sizes,
        local_size_ids,
        bool_types,
        int_types,
        int32_types,
        int64_types,
        float_types,
        float32_types,
        vec_types,
        struct_members,
        member_offsets,
        array_strides,
        ptr_types,
        psb_ptr_types,
        pc_vars,
        const_u32_words,
        const_u64_words,
        const_ids,
        const_zero_ids,
        const_true_ids,
        const_false_ids,
        undef_ids,
        op_names,
        funcs,
    })
}
