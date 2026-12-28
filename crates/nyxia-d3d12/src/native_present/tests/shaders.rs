use std::collections::HashMap;
use std::process::Command;

use super::super::shaders::{
    DEC_BINDING, DEC_BLOCK, DEC_DESCRIPTOR_SET, DEC_OFFSET, EXEC_MODEL_FRAGMENT, EXEC_MODEL_VERTEX,
    OP_DECORATE, OP_ENTRY_POINT, OP_MEMBER_DECORATE, OP_TYPE_INT, OP_TYPE_POINTER, OP_TYPE_STRUCT,
    OP_TYPE_VECTOR, OP_VARIABLE, SC_PUSH_CONSTANT, SPIRV_MAGIC, SPIRV_VERSION_1_6,
};
use super::super::{
    blit_fragment_spirv, blit_vertex_spirv, overlay_mesh_fragment_spirv, overlay_mesh_vertex_spirv,
};

#[test]
fn blit_spirv_matches_gantry_root_and_descriptor_abi() {
    let vs = blit_vertex_spirv();
    let fs = blit_fragment_spirv();

    // Verify SPIR-V magic/version and structural invariants matching Gantry's `Module::scan`.
    for (name, words, expected_model) in [
        ("vs", &vs, EXEC_MODEL_VERTEX),
        ("fs", &fs, EXEC_MODEL_FRAGMENT),
    ] {
        assert!(words.len() >= 5, "{name} too short");
        assert_eq!(words[0], SPIRV_MAGIC, "{name} magic");
        assert!(
            words[1] <= SPIRV_VERSION_1_6 && (words[1] & 0xFF00_00FF) == 0,
            "{name} version"
        );

        let mut at = 5usize;
        let mut found_entry = false;
        let mut push_blocks: Vec<u32> = Vec::new();
        let mut offsets: HashMap<(u32, u32), u32> = HashMap::new();
        let mut sets: HashMap<u32, u32> = HashMap::new();
        let mut bindings: HashMap<u32, u32> = HashMap::new();
        let mut structs: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut u32_ty = None;
        let mut uvec2_ty = None;
        let mut pointers: HashMap<u32, (u32, u32)> = HashMap::new();
        let mut vars: Vec<(u32, u32, u32)> = Vec::new();
        let mut blocks: Vec<u32> = Vec::new();

        while at < words.len() {
            let count = (words[at] >> 16) as usize;
            let op = words[at] & 0xFFFF;
            assert!(
                count > 0 && at + count <= words.len(),
                "{name} truncated op"
            );
            let ops = &words[at + 1..at + count];
            match op {
                OP_ENTRY_POINT => {
                    if ops[0] == expected_model {
                        found_entry = true;
                    }
                }
                OP_DECORATE => match ops[1] {
                    DEC_BLOCK => blocks.push(ops[0]),
                    DEC_DESCRIPTOR_SET => {
                        sets.insert(ops[0], ops[2]);
                    }
                    DEC_BINDING => {
                        bindings.insert(ops[0], ops[2]);
                    }
                    _ => {}
                },
                OP_MEMBER_DECORATE => {
                    if ops[2] == DEC_OFFSET {
                        offsets.insert((ops[0], ops[1]), ops[3]);
                    }
                }
                OP_TYPE_INT => {
                    if ops[1] == 32 && ops[2] == 0 {
                        u32_ty = Some(ops[0]);
                    }
                }
                OP_TYPE_VECTOR => {
                    if Some(ops[1]) == u32_ty && ops[2] == 2 {
                        uvec2_ty = Some(ops[0]);
                    }
                }
                OP_TYPE_STRUCT => {
                    structs.insert(ops[0], ops[1..].to_vec());
                }
                OP_TYPE_POINTER => {
                    pointers.insert(ops[0], (ops[1], ops[2]));
                }
                OP_VARIABLE => {
                    vars.push((ops[1], ops[0], ops[2]));
                    if ops[2] == SC_PUSH_CONSTANT {
                        push_blocks.push(ops[0]);
                    }
                }
                _ => {}
            }
            at += count;
        }
        assert!(
            found_entry,
            "{name} missing entry point for model {expected_model}"
        );
        assert_eq!(
            push_blocks.len(),
            1,
            "{name} must have exactly one PushConstant block"
        );
        let (_, block_ty) = pointers[&push_blocks[0]];
        assert!(
            blocks.contains(&block_ty),
            "{name} push struct must be decorated Block"
        );
        let members = &structs[&block_ty];
        assert_eq!(
            members.len(),
            2,
            "{name} push block must have 2 uvec2 members"
        );
        assert_eq!(Some(members[0]), uvec2_ty, "{name} member 0 must be uvec2");
        assert_eq!(Some(members[1]), uvec2_ty, "{name} member 1 must be uvec2");
        assert_eq!(
            offsets.get(&(block_ty, 0)),
            Some(&0),
            "{name} member 0 offset 0"
        );
        assert_eq!(
            offsets.get(&(block_ty, 1)),
            Some(&8),
            "{name} member 1 offset 8"
        );

        if expected_model == EXEC_MODEL_FRAGMENT {
            let mut pairs: Vec<(u32, u32)> = sets
                .iter()
                .map(|(&var_id, &set)| (set, bindings[&var_id]))
                .collect();
            pairs.sort_unstable();
            assert_eq!(
                pairs,
                vec![(0, 0), (0, 1)],
                "fragment must bind set 0 bindings 0 & 1"
            );
        } else {
            assert!(
                sets.is_empty() && bindings.is_empty(),
                "vertex must have no descriptor bindings"
            );
        }
    }
}

#[test]
fn overlay_mesh_spirv_matches_gantry_root_and_descriptor_abi() {
    let vs = overlay_mesh_vertex_spirv();
    let fs = overlay_mesh_fragment_spirv();

    for (name, words, expected_model) in [
        ("mesh_vs", &vs, EXEC_MODEL_VERTEX),
        ("mesh_fs", &fs, EXEC_MODEL_FRAGMENT),
    ] {
        assert!(words.len() >= 5, "{name} too short");
        assert_eq!(words[0], SPIRV_MAGIC, "{name} magic");
        assert_eq!(words[1], SPIRV_VERSION_1_6, "{name} version");

        let mut at = 5usize;
        let mut found_entry = false;
        let mut push_blocks: Vec<u32> = Vec::new();
        let mut offsets: HashMap<(u32, u32), u32> = HashMap::new();
        let mut sets: HashMap<u32, u32> = HashMap::new();
        let mut bindings: HashMap<u32, u32> = HashMap::new();
        let mut structs: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut pointers: HashMap<u32, (u32, u32)> = HashMap::new();
        let mut blocks: Vec<u32> = Vec::new();

        while at < words.len() {
            let count = (words[at] >> 16) as usize;
            let op = words[at] & 0xFFFF;
            assert!(
                count > 0 && at + count <= words.len(),
                "{name} truncated op"
            );
            let ops = &words[at + 1..at + count];
            match op {
                OP_ENTRY_POINT => {
                    if ops[0] == expected_model {
                        found_entry = true;
                    }
                }
                OP_DECORATE => match ops[1] {
                    DEC_BLOCK => blocks.push(ops[0]),
                    DEC_DESCRIPTOR_SET => {
                        sets.insert(ops[0], ops[2]);
                    }
                    DEC_BINDING => {
                        bindings.insert(ops[0], ops[2]);
                    }
                    _ => {}
                },
                OP_MEMBER_DECORATE => {
                    if ops[2] == DEC_OFFSET {
                        offsets.insert((ops[0], ops[1]), ops[3]);
                    }
                }
                OP_TYPE_STRUCT => {
                    structs.insert(ops[0], ops[1..].to_vec());
                }
                OP_TYPE_POINTER => {
                    pointers.insert(ops[0], (ops[1], ops[2]));
                }
                OP_VARIABLE => {
                    if ops[2] == SC_PUSH_CONSTANT {
                        push_blocks.push(ops[0]);
                    }
                }
                _ => {}
            }
            at += count;
        }
        assert!(found_entry, "{name} missing entry point");
        assert_eq!(
            push_blocks.len(),
            1,
            "{name} must have 1 PushConstant block"
        );
        let (_, block_ty) = pointers[&push_blocks[0]];
        assert!(
            blocks.contains(&block_ty),
            "{name} push struct must be Block"
        );
        let members = &structs[&block_ty];
        assert_eq!(
            members.len(),
            6,
            "{name} push block must have 6 members (4 u32 constants + 2 uvec2 tables = 32 bytes)"
        );
        assert_eq!(offsets.get(&(block_ty, 0)), Some(&0));
        assert_eq!(offsets.get(&(block_ty, 1)), Some(&4));
        assert_eq!(offsets.get(&(block_ty, 2)), Some(&8));
        assert_eq!(offsets.get(&(block_ty, 3)), Some(&12));
        assert_eq!(offsets.get(&(block_ty, 4)), Some(&16));
        assert_eq!(offsets.get(&(block_ty, 5)), Some(&24));

        if expected_model == EXEC_MODEL_FRAGMENT {
            let mut pairs: Vec<(u32, u32)> = sets
                .iter()
                .map(|(&var_id, &set)| (set, bindings[&var_id]))
                .collect();
            pairs.sort_unstable();
            assert_eq!(pairs, vec![(0, 0), (0, 1)]);
        } else {
            assert!(sets.is_empty() && bindings.is_empty());
        }
    }
}

#[test]
fn blit_spirv_modules_pass_spirv_val_when_available() {
    let vs = blit_vertex_spirv();
    let fs = blit_fragment_spirv();
    let mesh_vs = overlay_mesh_vertex_spirv();
    let mesh_fs = overlay_mesh_fragment_spirv();
    assert_eq!(vs[0], SPIRV_MAGIC);
    assert_eq!(fs[0], SPIRV_MAGIC);
    assert_eq!(mesh_vs[0], SPIRV_MAGIC);
    assert_eq!(mesh_fs[0], SPIRV_MAGIC);
    assert_eq!(vs[1], SPIRV_VERSION_1_6);
    assert_eq!(fs[1], SPIRV_VERSION_1_6);
    assert_eq!(mesh_vs[1], SPIRV_VERSION_1_6);
    assert_eq!(mesh_fs[1], SPIRV_VERSION_1_6);

    let Ok(check) = Command::new("spirv-val").arg("--version").output() else {
        return;
    };
    if !check.status.success() {
        return;
    }

    let dir = std::env::temp_dir().join(format!("nyxia_native_present_spv_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    for (name, words) in [
        ("blit.vert.spv", &vs),
        ("blit.frag.spv", &fs),
        ("overlay_mesh.vert.spv", &mesh_vs),
        ("overlay_mesh.frag.spv", &mesh_fs),
    ] {
        let path = dir.join(name);
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&path, bytes).expect("write spv");
        let out = Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3"])
            .arg(&path)
            .output()
            .expect("run spirv-val");
        let _ = std::fs::remove_file(&path);
        assert!(
            out.status.success(),
            "{name} failed spirv-val:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
