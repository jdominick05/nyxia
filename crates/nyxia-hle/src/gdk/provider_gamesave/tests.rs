use std::collections::BTreeMap;
use std::ffi::{CStr, CString, c_void};
use std::fs;
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use super::super::async_ops::XAsyncBlock;
use super::super::common::{
    E_FAIL, E_GS_BLOB_NOT_FOUND, E_GS_PROVIDED_BUFFER_TOO_SMALL, S_OK, XUserHandle,
};
use super::persistence::{
    FAIL_NEXT_PERSIST, container_file_path, crc32_ieee, hex_prefix_lower, parse_container_file,
    partition_dir_path, serialize_container_file, sha256,
};
use super::state::{ContainerEntry, SaveKey};
use super::*;

static PERSIST_TEST_LOCK: Mutex<()> = Mutex::new(());

struct TestDir(PathBuf);

impl TestDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "nyxia-gamesave-test-{tag}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create test dir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RecordedContainer {
    name: String,
    display_name: String,
    blob_count: u32,
    total_size: u64,
    last_modified_time: i64,
}

extern "win64" fn collect_containers(
    info: *const XGameSaveContainerInfo,
    context: *mut c_void,
) -> bool {
    // SAFETY: called synchronously by `invoke_container_callbacks` with live pointers.
    unsafe {
        let info = &*info;
        let out = &mut *(context as *mut Vec<RecordedContainer>);
        let name = CStr::from_ptr(info.name as *const i8)
            .to_string_lossy()
            .into_owned();
        let display_name = CStr::from_ptr(info.display_name as *const i8)
            .to_string_lossy()
            .into_owned();
        out.push(RecordedContainer {
            name,
            display_name,
            blob_count: info.blob_count,
            total_size: info.total_size,
            last_modified_time: info.last_modified_time,
        });
    }
    true
}

fn open_provider(xuid: u64, scid: &str) -> (XUserHandle, XGameSaveProviderHandle) {
    let user = super::super::user::alloc_user(xuid, 1);
    let scid_c = CString::new(scid).expect("scid cstr");
    let mut provider: XGameSaveProviderHandle = std::ptr::null_mut();
    // SAFETY: valid CString and writable out-pointer.
    let hr = unsafe {
        win64_xgame_save_initialize_provider(
            user,
            scid_c.as_ptr() as *const u8,
            false,
            &mut provider,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!provider.is_null());
    (user, provider)
}

fn close_provider_and_user(user: XUserHandle, provider: XGameSaveProviderHandle) {
    win64_xgame_save_close_provider(provider);
    super::super::user::win64_xuser_close_handle(user);
}

fn list_containers(provider: XGameSaveProviderHandle) -> Vec<RecordedContainer> {
    let mut out = Vec::new();
    // SAFETY: `out` lives for the entire synchronous enumeration call.
    let hr = unsafe {
        win64_xgame_save_enumerate_container_info(
            provider,
            (&mut out as *mut Vec<RecordedContainer>).cast(),
            Some(collect_containers),
        )
    };
    assert_eq!(hr, S_OK);
    out
}

fn read_blob(
    provider: XGameSaveProviderHandle,
    container_name: &str,
    blob_name: &str,
) -> Result<Vec<u8>, i32> {
    let cname = CString::new(container_name).unwrap();
    let mut container: XGameSaveContainerHandle = std::ptr::null_mut();
    // SAFETY: valid pointers.
    let hr = unsafe {
        win64_xgame_save_create_container(provider, cname.as_ptr() as *const u8, &mut container)
    };
    if hr != S_OK {
        return Err(hr);
    }
    let bname = CString::new(blob_name).unwrap();
    let names = [bname.as_ptr() as *const u8];
    let mut count = 1u32;
    let mut buf = vec![0u8; size_of::<XGameSaveBlob>() + blob_name.len() + 1 + 4096];
    // SAFETY: valid pointers and sized buffer.
    let mut read_hr = unsafe {
        win64_xgame_save_read_blob_data(
            container,
            names.as_ptr(),
            &mut count,
            buf.len(),
            buf.as_mut_ptr().cast(),
        )
    };
    if read_hr == E_GS_PROVIDED_BUFFER_TOO_SMALL {
        // Re-read with a larger buffer when testing multi-megabyte blobs.
        let mut async_block = XAsyncBlock::default();
        // SAFETY: valid pointers.
        let async_hr = unsafe {
            win64_xgame_save_read_blob_data_async(container, names.as_ptr(), 1, &mut async_block)
        };
        if async_hr != S_OK {
            win64_xgame_save_close_container(container);
            return Err(async_hr);
        }
        let mut needed = 0usize;
        // SAFETY: valid async block.
        let _ = unsafe {
            super::super::async_ops::win64_xasync_get_result_size(&mut async_block, &mut needed)
        };
        buf.resize(needed.max(size_of::<XGameSaveBlob>()), 0);
        let mut out_count = 0u32;
        // SAFETY: valid buffer of exact size `needed`.
        read_hr = unsafe {
            win64_xgame_save_read_blob_data_result(
                &mut async_block,
                buf.len(),
                buf.as_mut_ptr().cast(),
                &mut out_count,
            )
        };
        count = out_count;
    }
    win64_xgame_save_close_container(container);
    if read_hr != S_OK {
        return Err(read_hr);
    }
    assert_eq!(count, 1);
    // SAFETY: `pack_blobs_into_buffer` initialized entry 0 inside `buf`.
    let blob = unsafe { std::ptr::read_unaligned(buf.as_ptr().cast::<XGameSaveBlob>()) };
    // SAFETY: `blob.data` points inside `buf` for `blob.info.size` bytes.
    let data = unsafe { std::slice::from_raw_parts(blob.data, blob.info.size as usize) };
    Ok(data.to_vec())
}

fn write_container_update(
    provider: XGameSaveProviderHandle,
    container_name: &str,
    display_name: Option<&str>,
    writes: &[(&str, &[u8])],
    deletes: &[&str],
) -> i32 {
    let cname = CString::new(container_name).unwrap();
    let mut container: XGameSaveContainerHandle = std::ptr::null_mut();
    // SAFETY: valid pointers.
    let hr = unsafe {
        win64_xgame_save_create_container(provider, cname.as_ptr() as *const u8, &mut container)
    };
    assert_eq!(hr, S_OK);

    let dn_c = display_name.map(|s| CString::new(s).unwrap());
    let dn_ptr = dn_c
        .as_ref()
        .map_or(std::ptr::null(), |c| c.as_ptr() as *const u8);
    let mut update: XGameSaveUpdateHandle = std::ptr::null_mut();
    // SAFETY: valid pointers.
    assert_eq!(
        unsafe { win64_xgame_save_create_update(container, dn_ptr, &mut update) },
        S_OK
    );
    for (blob_name, payload) in writes {
        let bn = CString::new(*blob_name).unwrap();
        // SAFETY: valid pointers and lengths.
        assert_eq!(
            unsafe {
                win64_xgame_save_submit_blob_write(
                    update,
                    bn.as_ptr() as *const u8,
                    payload.as_ptr(),
                    payload.len(),
                )
            },
            S_OK
        );
    }
    for blob_name in deletes {
        let bn = CString::new(*blob_name).unwrap();
        // SAFETY: valid pointers.
        assert_eq!(
            unsafe { win64_xgame_save_submit_blob_delete(update, bn.as_ptr() as *const u8) },
            S_OK
        );
    }
    let submit_hr = win64_xgame_save_submit_update(update);
    win64_xgame_save_close_update(update);
    win64_xgame_save_close_container(container);
    submit_hr
}

fn collect_all_rel_paths(root: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if let Ok(rel) = p.strip_prefix(root) {
                out.push(rel.to_string_lossy().into_owned());
            }
            if p.is_dir() {
                stack.push(p);
            }
        }
    }
    out.sort();
    out
}

#[test]
fn sha256_and_crc32_match_standard_vectors() {
    assert_eq!(
        hex_prefix_lower(&sha256(b""), 32),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        hex_prefix_lower(&sha256(b"abc"), 32),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        hex_prefix_lower(
            &sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            32
        ),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    assert_eq!(crc32_ieee(b"123456789"), 0xcbf4_3926);
}

#[test]
fn default_none_root_stays_in_memory_and_isolates_roots() {
    let _lock = PERSIST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir_a = TestDir::new("iso-a");
    let dir_b = TestDir::new("iso-b");
    let scid = "00000000-0000-0000-0000-000000000101";
    let xuid = 0x1111_2222_3333_4444;

    {
        let _g = enter_gamesave_root(None);
        let (u, p) = open_provider(xuid, scid);
        assert_eq!(
            write_container_update(p, "mem_only", Some("Mem"), &[("b", b"inmem")], &[]),
            S_OK
        );
        assert_eq!(read_blob(p, "mem_only", "b"), Ok(b"inmem".to_vec()));
        close_provider_and_user(u, p);
    }
    assert!(collect_all_rel_paths(dir_a.path()).is_empty());

    {
        let _g = enter_gamesave_root(Some(dir_a.path().to_path_buf()));
        let (u, p) = open_provider(xuid, scid);
        assert!(list_containers(p).is_empty());
        assert_eq!(
            write_container_update(p, "root_a", Some("Root A"), &[("b", b"alpha")], &[]),
            S_OK
        );
        close_provider_and_user(u, p);
    }

    {
        let _g = enter_gamesave_root(Some(dir_b.path().to_path_buf()));
        let (u, p) = open_provider(xuid, scid);
        assert!(list_containers(p).is_empty());
        assert_eq!(read_blob(p, "root_a", "b"), Err(E_GS_BLOB_NOT_FOUND));
        close_provider_and_user(u, p);
    }
}

#[test]
fn persistence_round_trip_covers_paths_case_empty_delete_and_quota() {
    let _lock = PERSIST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TestDir::new("round-trip");
    let scid = "secret-scid-00000000-0000-0000-0001";
    let xuid = 0x0102_0304_0506_0708;

    let expected_before: Vec<RecordedContainer>;
    let expected_quota: i64;
    {
        let _g = enter_gamesave_root(Some(dir.path().to_path_buf()));
        let (u, p) = open_provider(xuid, scid);

        // CreateContainer alone must remain handle-only (not persisted yet).
        let cname = CString::new("uncommitted").unwrap();
        let mut ch: XGameSaveContainerHandle = std::ptr::null_mut();
        // SAFETY: valid pointers.
        assert_eq!(
            unsafe { win64_xgame_save_create_container(p, cname.as_ptr() as *const u8, &mut ch) },
            S_OK
        );
        win64_xgame_save_close_container(ch);
        assert!(list_containers(p).is_empty());

        // Nested /, case-distinct (SaveA vs savea), Windows reserved (CON), and empty update.
        assert_eq!(
            write_container_update(
                p,
                "dir/sub/slot_1",
                Some("Nested Slot"),
                &[("header", b"HDR1"), ("payload", &[0xaa; 512])],
                &[],
            ),
            S_OK
        );
        assert_eq!(
            write_container_update(p, "SaveA", Some("Upper"), &[("v", b"UPPER")], &[]),
            S_OK
        );
        assert_eq!(
            write_container_update(p, "savea", Some("Lower"), &[("v", b"lower")], &[]),
            S_OK
        );
        assert_eq!(
            write_container_update(p, "CON", Some("Reserved"), &[("k", b"reserved")], &[]),
            S_OK
        );
        assert_eq!(
            write_container_update(p, "empty_box", Some("Empty Box"), &[], &[]),
            S_OK
        );
        // Delete one blob from nested container and keep the other.
        assert_eq!(
            write_container_update(p, "dir/sub/slot_1", None, &[], &["header"]),
            S_OK
        );
        // Create then delete a container.
        assert_eq!(
            write_container_update(p, "temp_del", Some("Temp"), &[("x", b"gone")], &[]),
            S_OK
        );
        let del_name = CString::new("temp_del").unwrap();
        // SAFETY: valid pointers.
        assert_eq!(
            unsafe { win64_xgame_save_delete_container(p, del_name.as_ptr() as *const u8) },
            S_OK
        );
        // Deleting a missing container succeeds cleanly.
        let missing_name = CString::new("does_not_exist").unwrap();
        // SAFETY: valid pointers.
        assert_eq!(
            unsafe { win64_xgame_save_delete_container(p, missing_name.as_ptr() as *const u8) },
            S_OK
        );

        expected_before = list_containers(p);
        let mut rem = 0i64;
        // SAFETY: valid writable pointer.
        assert_eq!(
            unsafe { win64_xgame_save_get_remaining_quota(p, &mut rem) },
            S_OK
        );
        expected_quota = rem;
        close_provider_and_user(u, p);
    }

    // Verify no raw guest strings appear anywhere in host paths.
    let rel_paths = collect_all_rel_paths(dir.path());
    assert_eq!(rel_paths.len(), 6); // 1 partition dir + 5 container files
    for rel in &rel_paths {
        assert!(!rel.contains("secret-scid"));
        assert!(!rel.contains("SaveA"));
        assert!(!rel.contains("savea"));
        assert!(!rel.contains("CON"));
        assert!(!rel.contains("slot_1"));
        assert!(!rel.contains("empty_box"));
    }

    // Simulated restart: re-enter root and verify fresh load from disk.
    {
        let _g = enter_gamesave_root(Some(dir.path().to_path_buf()));
        let (u, p) = open_provider(xuid, scid);

        let after = list_containers(p);
        assert_eq!(after, expected_before);
        assert_eq!(after.len(), 5);
        assert!(after.iter().all(|c| c.name != "uncommitted"));
        assert!(after.iter().all(|c| c.name != "temp_del"));

        let mut rem_after = 0i64;
        // SAFETY: valid writable pointer.
        assert_eq!(
            unsafe { win64_xgame_save_get_remaining_quota(p, &mut rem_after) },
            S_OK
        );
        assert_eq!(rem_after, expected_quota);

        assert_eq!(
            read_blob(p, "dir/sub/slot_1", "header"),
            Err(E_GS_BLOB_NOT_FOUND)
        );
        assert_eq!(
            read_blob(p, "dir/sub/slot_1", "payload"),
            Ok(vec![0xaa; 512])
        );
        assert_eq!(read_blob(p, "SaveA", "v"), Ok(b"UPPER".to_vec()));
        assert_eq!(read_blob(p, "savea", "v"), Ok(b"lower".to_vec()));
        assert_eq!(read_blob(p, "CON", "k"), Ok(b"reserved".to_vec()));
        close_provider_and_user(u, p);
    }
}

#[test]
fn corrupt_and_foreign_files_are_skipped_with_privacy_safe_diag() {
    let _lock = PERSIST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _trace_lock = crate::trace::lock_trace_for_test();
    let prev_trace = crate::trace::hle_trace_stderr_enabled();
    crate::trace::clear_hle_trace();
    crate::trace::set_hle_trace_stderr(true);

    let dir = TestDir::new("corrupt");
    let scid = "scid-corrupt-test";
    let xuid = 0x5555_6666_7777_8888;
    let key = SaveKey {
        scid: scid.to_string(),
        xuid,
    };

    {
        let _g = enter_gamesave_root(Some(dir.path().to_path_buf()));
        let (u, p) = open_provider(xuid, scid);
        assert_eq!(
            write_container_update(p, "good", Some("Good"), &[("b", b"ok")], &[]),
            S_OK
        );
        close_provider_and_user(u, p);
    }

    let pdir = partition_dir_path(dir.path(), &key);
    // Truncated header.
    fs::write(pdir.join("c_00000000000000000000000000000001.gs"), b"NXGS").unwrap();
    // Valid magic, bad checksum.
    let mut bad_crc = serialize_container_file(
        &key,
        "bad_crc",
        &ContainerEntry {
            display_name: "Bad".to_string(),
            blobs: BTreeMap::new(),
            last_modified_time: 123,
        },
    )
    .unwrap();
    let last = bad_crc.len() - 1;
    bad_crc[last] ^= 0xff;
    fs::write(container_file_path(dir.path(), &key, "bad_crc"), &bad_crc).unwrap();
    // Foreign container identity stored inside this partition.
    let foreign_key = SaveKey {
        scid: "other-scid".to_string(),
        xuid: 99,
    };
    let foreign_bytes = serialize_container_file(
        &foreign_key,
        "foreign",
        &ContainerEntry {
            display_name: "Foreign".to_string(),
            blobs: BTreeMap::new(),
            last_modified_time: 456,
        },
    )
    .unwrap();
    fs::write(
        container_file_path(dir.path(), &key, "foreign"),
        &foreign_bytes,
    )
    .unwrap();
    // Valid header/identity but filename does not match container_name hash.
    let renamed_bytes = serialize_container_file(
        &key,
        "real_name",
        &ContainerEntry {
            display_name: "Renamed".to_string(),
            blobs: BTreeMap::new(),
            last_modified_time: 789,
        },
    )
    .unwrap();
    fs::write(
        container_file_path(dir.path(), &key, "wrong_name"),
        &renamed_bytes,
    )
    .unwrap();

    let recent = {
        let _g = enter_gamesave_root(Some(dir.path().to_path_buf()));
        let (u, p) = open_provider(xuid, scid);
        let containers = list_containers(p);
        let recent = crate::trace::recent_hle_calls(crate::trace::HLE_TRACE_CAPACITY);
        assert_eq!(containers.len(), 1);
        assert_eq!(containers[0].name, "good");
        assert_eq!(read_blob(p, "good", "b"), Ok(b"ok".to_vec()));
        close_provider_and_user(u, p);
        recent
    };

    crate::trace::set_hle_trace_stderr(prev_trace);
    let current_thread = format!(" {:?}] ", std::thread::current().id());
    let skip_lines: Vec<&String> = recent
        .iter()
        .filter(|l| l.contains(&current_thread) && l.contains("XGameSave persistence skip"))
        .collect();
    assert!(
        skip_lines.len() >= 4,
        "expected skip diagnostics, got {recent:?}"
    );
    let dir_str = dir.path().to_string_lossy();
    for line in skip_lines {
        assert!(!line.contains(dir_str.as_ref()));
        assert!(!line.contains(scid));
        assert!(!line.contains("other-scid"));
        assert!(!line.contains("foreign"));
    }
}

#[test]
fn write_and_delete_failures_keep_memory_and_disk_consistent() {
    let _lock = PERSIST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TestDir::new("failures");
    let scid = "scid-failure-test";
    let xuid = 0xaaaa_bbbb_cccc_dddd;
    let key = SaveKey {
        scid: scid.to_string(),
        xuid,
    };

    let _g = enter_gamesave_root(Some(dir.path().to_path_buf()));
    let (u, p) = open_provider(xuid, scid);

    // Initial valid v1 write.
    assert_eq!(
        write_container_update(p, "slot1", Some("V1"), &[("data", b"v1-bytes")], &[]),
        S_OK
    );

    // Case 1: injected atomic write failure preserves v1 in memory, v1 on disk, and leaves update unsubmitted.
    let cname = CString::new("slot1").unwrap();
    let mut ch: XGameSaveContainerHandle = std::ptr::null_mut();
    // SAFETY: valid pointers.
    assert_eq!(
        unsafe { win64_xgame_save_create_container(p, cname.as_ptr() as *const u8, &mut ch) },
        S_OK
    );
    let mut upd: XGameSaveUpdateHandle = std::ptr::null_mut();
    let v2_dn = CString::new("V2").unwrap();
    // SAFETY: valid pointers.
    assert_eq!(
        unsafe { win64_xgame_save_create_update(ch, v2_dn.as_ptr() as *const u8, &mut upd) },
        S_OK
    );
    let bn = CString::new("data").unwrap();
    // SAFETY: valid pointers.
    assert_eq!(
        unsafe {
            win64_xgame_save_submit_blob_write(
                upd,
                bn.as_ptr() as *const u8,
                b"v2-bytes".as_ptr(),
                8,
            )
        },
        S_OK
    );
    FAIL_NEXT_PERSIST.store(true, Ordering::SeqCst);
    assert_eq!(win64_xgame_save_submit_update(upd), E_FAIL);
    assert_eq!(read_blob(p, "slot1", "data"), Ok(b"v1-bytes".to_vec()));
    let slot1_path = container_file_path(dir.path(), &key, "slot1");
    let (_, disk_entry) = parse_container_file(&slot1_path, &key).unwrap();
    assert_eq!(disk_entry.display_name, "V1");
    assert_eq!(disk_entry.blobs.get("data").unwrap(), b"v1-bytes");

    // Retry with the same unsubmitted update handle succeeds.
    assert_eq!(win64_xgame_save_submit_update(upd), S_OK);
    win64_xgame_save_close_update(upd);
    win64_xgame_save_close_container(ch);
    assert_eq!(read_blob(p, "slot1", "data"), Ok(b"v2-bytes".to_vec()));

    // Case 2: directory at destination causes rename failure + temp cleanup.
    let blocked_path = container_file_path(dir.path(), &key, "blocked");
    fs::create_dir_all(&blocked_path).unwrap();
    assert_eq!(
        write_container_update(p, "blocked", Some("Blocked"), &[("k", b"v")], &[]),
        E_FAIL
    );
    assert!(list_containers(p).iter().all(|c| c.name != "blocked"));
    let pdir = partition_dir_path(dir.path(), &key);
    let leftover_tmps: Vec<_> = fs::read_dir(&pdir)
        .unwrap()
        .flatten()
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("tmp"))
        .collect();
    assert!(leftover_tmps.is_empty());

    // Case 3: foreign file at destination refuses overwrite and preserves foreign bytes.
    let foreign_dest = container_file_path(dir.path(), &key, "collision");
    let foreign_key = SaveKey {
        scid: "foreign-scid".to_string(),
        xuid: 1234,
    };
    let foreign_bytes = serialize_container_file(
        &foreign_key,
        "other",
        &ContainerEntry {
            display_name: "Foreign".to_string(),
            blobs: BTreeMap::new(),
            last_modified_time: 1,
        },
    )
    .unwrap();
    fs::write(&foreign_dest, &foreign_bytes).unwrap();
    assert_eq!(
        write_container_update(p, "collision", Some("Mine"), &[("k", b"v")], &[]),
        E_FAIL
    );
    assert_eq!(fs::read(&foreign_dest).unwrap(), foreign_bytes);
    assert!(list_containers(p).iter().all(|c| c.name != "collision"));

    // Case 4: DeleteContainer fails with E_FAIL if removal fails (directory at path),
    // keeping the in-memory entry intact.
    fs::remove_file(&slot1_path).unwrap();
    fs::create_dir_all(&slot1_path).unwrap();
    assert_eq!(
        unsafe { win64_xgame_save_delete_container(p, cname.as_ptr() as *const u8) },
        E_FAIL
    );
    assert!(list_containers(p).iter().any(|c| c.name == "slot1"));

    close_provider_and_user(u, p);
}

#[test]
fn container_accumulating_above_16mib_persists_and_reloads() {
    let _lock = PERSIST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TestDir::new("large-container");
    let scid = "scid-large-container";
    let xuid = 0x9999_0000_1111_2222;
    let nine_mib = vec![0x5a_u8; 9 * 1024 * 1024];

    {
        let _g = enter_gamesave_root(Some(dir.path().to_path_buf()));
        let (u, p) = open_provider(xuid, scid);
        assert_eq!(
            write_container_update(p, "big", Some("Big"), &[("part1", &nine_mib)], &[]),
            S_OK
        );
        assert_eq!(
            write_container_update(p, "big", None, &[("part2", &nine_mib)], &[]),
            S_OK
        );
        close_provider_and_user(u, p);
    }

    {
        let _g = enter_gamesave_root(Some(dir.path().to_path_buf()));
        let (u, p) = open_provider(xuid, scid);
        let containers = list_containers(p);
        assert_eq!(containers.len(), 1);
        assert_eq!(containers[0].blob_count, 2);
        assert_eq!(containers[0].total_size, (18 * 1024 * 1024) as u64);
        let mut rem = 0i64;
        // SAFETY: valid writable pointer.
        assert_eq!(
            unsafe { win64_xgame_save_get_remaining_quota(p, &mut rem) },
            S_OK
        );
        assert_eq!(
            rem,
            (XGAMESAVE_DEFAULT_QUOTA_BYTES as i64) - (18 * 1024 * 1024) as i64
        );
        close_provider_and_user(u, p);
    }
}

#[test]
fn overlapping_guards_and_out_of_order_drops_preserve_roots_and_handles() {
    let _lock = PERSIST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir_a = TestDir::new("ooo-a");
    let dir_b = TestDir::new("ooo-b");
    let scid = "scid-overlap-test";
    let xuid = 0x1234_5678_9abc_def0;

    let g_a = enter_gamesave_root(Some(dir_a.path().to_path_buf()));
    let (u_a, p_a) = open_provider(xuid, scid);
    assert_eq!(
        write_container_update(p_a, "slot", Some("A"), &[("v", b"from-a")], &[]),
        S_OK
    );

    let g_b = enter_gamesave_root(Some(dir_b.path().to_path_buf()));
    let (u_b, p_b) = open_provider(xuid, scid);
    assert_eq!(
        write_container_update(p_b, "slot", Some("B"), &[("v", b"from-b")], &[]),
        S_OK
    );

    // Enter an ephemeral fallback guard and drop g_a out of order while p_a/p_b remain live.
    let g_none = enter_gamesave_root(None);
    drop(g_a);

    // Both open handles must stay pinned to the exact roots they were opened under.
    assert_eq!(read_blob(p_a, "slot", "v"), Ok(b"from-a".to_vec()));
    assert_eq!(read_blob(p_b, "slot", "v"), Ok(b"from-b".to_vec()));

    // Updates through p_a must still persist to dir_a, never dir_b or memory-only.
    assert_eq!(
        write_container_update(p_a, "slot", Some("A2"), &[("v", b"from-a-v2")], &[]),
        S_OK
    );
    drop(g_none);
    assert_eq!(read_blob(p_b, "slot", "v"), Ok(b"from-b".to_vec()));

    // A new provider allocated while g_b is still top of stack sees dir_b, not dir_a.
    let (u_b2, p_b2) = open_provider(xuid, scid);
    assert_eq!(read_blob(p_b2, "slot", "v"), Ok(b"from-b".to_vec()));
    close_provider_and_user(u_b2, p_b2);
    close_provider_and_user(u_b, p_b);
    drop(g_b);
    close_provider_and_user(u_a, p_a);

    // Fresh reload from dir_a confirms A2 persisted accurately.
    let _g_reload = enter_gamesave_root(Some(dir_a.path().to_path_buf()));
    let (u_r, p_r) = open_provider(xuid, scid);
    assert_eq!(read_blob(p_r, "slot", "v"), Ok(b"from-a-v2".to_vec()));
    close_provider_and_user(u_r, p_r);
}

#[test]
fn concurrent_kernel_contexts_isolate_persistent_and_ephemeral_sessions() {
    let _lock = PERSIST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir_a = TestDir::new("ctx-a");
    let dir_b = TestDir::new("ctx-b");
    let scid = "scid-concurrent-ctx";
    let xuid = 0xfeed_face_cafe_babe;

    let make_ctx = |console_dir: Option<PathBuf>, gamesave_dir: Option<PathBuf>| {
        let vfs: std::sync::Arc<dyn nyxia_vfs::TitleVfs> =
            std::sync::Arc::new(nyxia_vfs::LooseDirVfs::open(dir_a.path()).unwrap());
        let mem: std::sync::Arc<dyn nyxia_os::HostMemory> =
            std::sync::Arc::from(nyxia_os::default_memory());
        let clock: std::sync::Arc<dyn nyxia_os::HostClock> =
            std::sync::Arc::from(nyxia_os::default_clock());
        match console_dir {
            Some(cdir) => crate::kernel::KernelContext::with_storage_roots(
                vfs,
                mem,
                clock,
                cdir,
                gamesave_dir,
            ),
            None => crate::kernel::KernelContext::new(vfs, mem, clock),
        }
    };

    // Even if a global fallback root is active, KernelContext::new stays strictly ephemeral.
    let _g_fallback = enter_gamesave_root(Some(dir_b.path().to_path_buf()));
    let ctx_a = make_ctx(
        Some(dir_a.path().join("console")),
        Some(dir_a.path().join("gamesave")),
    );
    let ctx_mem = make_ctx(None, None);

    let t1 = std::thread::spawn(move || {
        let _guard = crate::kernel::KernelContext::enter(&ctx_a);
        let (u, p) = open_provider(xuid, scid);
        assert_eq!(
            write_container_update(p, "slot", Some("CtxA"), &[("v", b"persist-a")], &[]),
            S_OK
        );
        close_provider_and_user(u, p);
    });
    let t2 = std::thread::spawn(move || {
        let _guard = crate::kernel::KernelContext::enter(&ctx_mem);
        let (u, p) = open_provider(xuid, scid);
        assert_eq!(
            write_container_update(p, "slot", Some("Mem"), &[("v", b"ephemeral")], &[]),
            S_OK
        );
        assert_eq!(read_blob(p, "slot", "v"), Ok(b"ephemeral".to_vec()));
        close_provider_and_user(u, p);
    });
    t1.join().unwrap();
    t2.join().unwrap();

    // Ephemeral session must never write to either persistent directory.
    assert!(collect_all_rel_paths(dir_b.path()).is_empty());
    assert_eq!(
        collect_all_rel_paths(&dir_a.path().join("gamesave")).len(),
        2
    );

    // Reload ctx_a fresh and confirm persisted bytes are intact.
    let ctx_a_reload = make_ctx(
        Some(dir_a.path().join("console")),
        Some(dir_a.path().join("gamesave")),
    );
    {
        let _guard = crate::kernel::KernelContext::enter(&ctx_a_reload);
        let (u, p) = open_provider(xuid, scid);
        assert_eq!(read_blob(p, "slot", "v"), Ok(b"persist-a".to_vec()));
        close_provider_and_user(u, p);
    }
}

#[test]
fn corrupt_destination_file_is_replaced_on_commit_while_foreign_is_refused() {
    let _lock = PERSIST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TestDir::new("corrupt-overwrite");
    let scid = "scid-corrupt-overwrite";
    let xuid = 0x2468_1357_2468_1357;
    let key = SaveKey {
        scid: scid.to_string(),
        xuid,
    };

    // Write a corrupt truncated file directly at the container's hashed destination.
    let dest = container_file_path(dir.path(), &key, "slot_corrupt");
    fs::create_dir_all(dest.parent().unwrap()).unwrap();
    fs::write(&dest, b"NXGSAVE1-corrupt-garbage").unwrap();

    {
        let _g = enter_gamesave_root(Some(dir.path().to_path_buf()));
        let (u, p) = open_provider(xuid, scid);
        assert!(list_containers(p).is_empty());
        assert_eq!(
            write_container_update(p, "slot_corrupt", Some("Healed"), &[("v", b"good")], &[]),
            S_OK
        );
        close_provider_and_user(u, p);
    }

    {
        let _g = enter_gamesave_root(Some(dir.path().to_path_buf()));
        let (u, p) = open_provider(xuid, scid);
        let containers = list_containers(p);
        assert_eq!(containers.len(), 1);
        assert_eq!(containers[0].display_name, "Healed");
        assert_eq!(read_blob(p, "slot_corrupt", "v"), Ok(b"good".to_vec()));
        close_provider_and_user(u, p);
    }
}

#[test]
fn browse_gamesave_root_empty_missing_populated_and_corrupt_files() {
    let _lock = PERSIST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let base = TestDir::new("browse-root");

    // 1. Missing root returns empty inventory with full per-partition quota.
    let missing = base.path().join("does-not-exist");
    let inv_missing = browse_gamesave_root(&missing).expect("missing root ok");
    assert!(inv_missing.is_empty());
    assert_eq!(inv_missing.used_bytes, 0);
    assert_eq!(
        inv_missing.partition_quota_bytes,
        XGAMESAVE_DEFAULT_QUOTA_BYTES
    );
    assert_eq!(inv_missing.skipped_files, 0);
    assert_eq!(inv_missing.total_containers(), 0);
    assert_eq!(inv_missing.total_blobs(), 0);

    // 2. Non-directory root fails closed with privacy-safe error.
    let not_a_dir = base.path().join("secret-user-marker-file");
    fs::write(&not_a_dir, b"file").unwrap();
    let err = browse_gamesave_root(&not_a_dir).unwrap_err();
    assert_eq!(err, GameSaveBrowseError::NotADirectory);
    assert!(!err.to_string().contains("secret-user-marker-file"));

    // 3. Populate two partitions via the real XGameSave provider.
    let root = base.path().join("gamesave");
    fs::create_dir_all(&root).unwrap();
    let scid_a = "00000000-0000-0000-0000-00000000000a";
    let scid_b = "00000000-0000-0000-0000-00000000000b";
    let xuid_a = 0x0009_0000_0000_0001u64;
    let xuid_b = 0x0009_0000_0000_0002u64;

    {
        let _g = enter_gamesave_root(Some(root.clone()));
        let (u1, p1) = open_provider(xuid_a, scid_a);
        assert_eq!(
            write_container_update(
                p1,
                "profile/slot_1",
                Some("Main Slot"),
                &[("header", b"HDR1"), ("payload.bin", &[0xAB; 64])],
                &[],
            ),
            S_OK
        );
        assert_eq!(
            write_container_update(p1, "Save", Some("Upper"), &[("k", b"123")], &[]),
            S_OK
        );
        assert_eq!(
            write_container_update(p1, "save", Some("Lower"), &[("k", b"4567")], &[]),
            S_OK
        );
        close_provider_and_user(u1, p1);

        let (u2, p2) = open_provider(xuid_b, scid_b);
        assert_eq!(
            write_container_update(p2, "settings", Some("Settings"), &[("cfg", b"xyz")], &[]),
            S_OK
        );
        close_provider_and_user(u2, p2);
    }

    // Inject corrupt .gs inside partition A, misplaced .gs in root, and ignored .tmp.
    let key_a = SaveKey {
        scid: scid_a.to_string(),
        xuid: xuid_a,
    };
    let part_a_dir = partition_dir_path(&root, &key_a);
    fs::write(
        part_a_dir.join("c_00000000000000000000000000000000.gs"),
        b"bad",
    )
    .unwrap();
    fs::write(part_a_dir.join(".leftover.tmp"), b"ignored").unwrap();
    fs::write(root.join("stray.gs"), b"misplaced").unwrap();

    let inv = browse_gamesave_root(&root).expect("browse populated root");
    assert_eq!(inv.partitions.len(), 2);
    assert_eq!(inv.total_containers(), 4);
    assert_eq!(inv.total_blobs(), 5);
    // 4 + 64 + 3 + 4 + 3 = 78 bytes
    assert_eq!(inv.used_bytes, 78);
    assert_eq!(inv.partition_quota_bytes, XGAMESAVE_DEFAULT_QUOTA_BYTES);
    // 1 corrupt .gs inside partition A + 1 misplaced stray.gs in root.
    assert_eq!(inv.skipped_files, 2);

    let pa = &inv.partitions[0];
    assert_eq!(pa.scid, scid_a);
    assert_eq!(pa.xuid, xuid_a);
    assert_eq!(pa.used_bytes, 75);
    assert_eq!(pa.remaining_quota_bytes, XGAMESAVE_DEFAULT_QUOTA_BYTES - 75);
    assert_eq!(pa.skipped_files, 1);
    assert_eq!(pa.containers.len(), 3);
    assert_eq!(pa.containers[0].name, "Save");
    assert_eq!(pa.containers[1].name, "profile/slot_1");
    assert_eq!(pa.containers[1].display_name, "Main Slot");
    assert_eq!(pa.containers[1].blob_count(), 2);
    assert_eq!(pa.containers[1].total_size_bytes, 68);
    assert_eq!(pa.containers[2].name, "save");

    let pb = &inv.partitions[1];
    assert_eq!(pb.scid, scid_b);
    assert_eq!(pb.xuid, xuid_b);
    assert_eq!(pb.used_bytes, 3);
    assert_eq!(pb.skipped_files, 0);
}

#[test]
fn delete_gamesave_container_and_clear_root_validate_identity_and_safety() {
    let _lock = PERSIST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TestDir::new("browse-delete");
    let scid = "00000000-0000-0000-0000-0000000000aa";
    let xuid = 0x0009_0000_0000_0009u64;

    {
        let _g = enter_gamesave_root(Some(dir.path().to_path_buf()));
        let (u, p) = open_provider(xuid, scid);
        assert_eq!(
            write_container_update(p, "alpha", Some("Alpha"), &[("b", b"aaa")], &[]),
            S_OK
        );
        assert_eq!(
            write_container_update(p, "beta", Some("Beta"), &[("b", b"bbbb")], &[]),
            S_OK
        );
        close_provider_and_user(u, p);
    }

    // Invalid SCID and invalid container names fail closed.
    assert_eq!(
        delete_gamesave_container(dir.path(), "", xuid, "alpha"),
        Err(GameSaveBrowseError::InvalidScid)
    );
    assert_eq!(
        delete_gamesave_container(dir.path(), scid, xuid, "../escape"),
        Err(GameSaveBrowseError::InvalidContainerName)
    );

    // Delete alpha only.
    assert_eq!(
        delete_gamesave_container(dir.path(), scid, xuid, "alpha"),
        Ok(true)
    );
    assert_eq!(
        delete_gamesave_container(dir.path(), scid, xuid, "alpha"),
        Ok(false)
    );
    let inv = browse_gamesave_root(dir.path()).unwrap();
    assert_eq!(inv.total_containers(), 1);
    assert_eq!(inv.partitions[0].containers[0].name, "beta");

    // Corrupt file at hashed container path is refused (never blindly deleted).
    let key = SaveKey {
        scid: scid.to_string(),
        xuid,
    };
    let corrupt_target = container_file_path(dir.path(), &key, "corrupt_slot");
    fs::write(&corrupt_target, b"NOT_NXGSAVE1").unwrap();
    assert_eq!(
        delete_gamesave_container(dir.path(), scid, xuid, "corrupt_slot"),
        Err(GameSaveBrowseError::IdentityMismatch)
    );
    assert!(corrupt_target.exists());

    // Add unrelated file and run clear_gamesave_root: only valid NXGSAVE1 beta is removed.
    let unrelated = dir.path().join("notes.txt");
    fs::write(&unrelated, b"keep me").unwrap();
    assert_eq!(clear_gamesave_root(dir.path()), Ok(1));
    assert!(unrelated.exists());
    assert!(corrupt_target.exists());
    let inv_after = browse_gamesave_root(dir.path()).unwrap();
    assert!(inv_after.is_empty());
}

#[test]
fn loose_export_and_import_roundtrip_preserves_metadata_and_bytes() {
    let _lock = PERSIST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TestDir::new("loose-roundtrip");
    let src_root = work.path().join("src_gamesave");
    let export_dir = work.path().join("exported");
    let dst_root = work.path().join("dst_gamesave");

    let scid1 = "00000000-0000-0000-0000-000000000111";
    let scid2 = "00000000-0000-0000-0000-000000000222";
    let xuid1 = 0xDEAD_BEEF_CAFE_0001u64; // > 2^53 to verify lossless u64 JSON encoding
    let xuid2 = 0x0009_0000_0000_0007u64;
    let binary_blob: Vec<u8> = (0..=255u8).collect();

    {
        let _g = enter_gamesave_root(Some(src_root.clone()));
        let (u1, p1) = open_provider(xuid1, scid1);
        assert_eq!(
            write_container_update(
                p1,
                "profile/slot_1",
                Some("Run #1 \"Quoted\" — Café"),
                &[
                    ("bin/data.sav", &binary_blob),
                    ("meta", b"ok"),
                    (r"nested\..\slot_0.sav", b"backslash-and-dots"),
                ],
                &[],
            ),
            S_OK
        );
        assert_eq!(
            write_container_update(p1, "Save", Some("Case Upper"), &[("v", b"UP")], &[]),
            S_OK
        );
        assert_eq!(
            write_container_update(p1, "save", Some("Case Lower"), &[("v", b"lo")], &[]),
            S_OK
        );
        // Empty container (0 blobs).
        assert_eq!(
            write_container_update(p1, "empty_box", Some("Empty"), &[], &[]),
            S_OK
        );
        close_provider_and_user(u1, p1);

        let (u2, p2) = open_provider(xuid2, scid2);
        assert_eq!(
            write_container_update(p2, "config", Some("Config"), &[("opts", b"12345")], &[]),
            S_OK
        );
        close_provider_and_user(u2, p2);
    }

    let before_inv = browse_gamesave_root(&src_root).expect("browse source");
    let exported = export_loose_saves(&src_root, &export_dir).expect("export loose saves");
    assert_eq!(exported.schema_version, LOOSE_EXPORT_SCHEMA_VERSION);
    assert_eq!(exported.partition_count, 2);
    assert_eq!(exported.container_count, 5);
    assert_eq!(exported.blob_count, 6);
    assert_eq!(exported.total_bytes, 256 + 2 + 18 + 2 + 2 + 5);
    assert_eq!(exported.skipped_files, 0);
    assert!(export_dir.join(LOOSE_EXPORT_MANIFEST_FILENAME).is_file());

    // Exporting again into a non-empty folder must fail closed.
    assert_eq!(
        export_loose_saves(&src_root, &export_dir),
        Err(GameSaveExportError::DestinationNonEmpty)
    );

    // Import into a brand-new gamesave root.
    let imported = import_loose_saves(&export_dir, &dst_root, ImportConflictPolicy::FailIfNonEmpty)
        .expect("import loose saves");
    assert_eq!(imported.partition_count, 2);
    assert_eq!(imported.container_count, 5);
    assert_eq!(imported.blob_count, 6);
    assert_eq!(imported.total_bytes, exported.total_bytes);
    assert!(!imported.backup_created);
    assert_eq!(imported.backup_dir_name, None);

    // Inventory matches source byte-for-byte including timestamps, display names, and high-bit XUID.
    let after_inv = browse_gamesave_root(&dst_root).expect("browse imported");
    assert_eq!(after_inv, before_inv);

    // Verify real XGameSaveProvider reads back exact blob bytes including backslash/dot-dot blob names.
    {
        let _g = enter_gamesave_root(Some(dst_root.clone()));
        let (u1, p1) = open_provider(xuid1, scid1);
        assert_eq!(
            read_blob(p1, "profile/slot_1", "bin/data.sav"),
            Ok(binary_blob)
        );
        assert_eq!(read_blob(p1, "profile/slot_1", "meta"), Ok(b"ok".to_vec()));
        assert_eq!(
            read_blob(p1, "profile/slot_1", r"nested\..\slot_0.sav"),
            Ok(b"backslash-and-dots".to_vec())
        );
        assert_eq!(read_blob(p1, "Save", "v"), Ok(b"UP".to_vec()));
        assert_eq!(read_blob(p1, "save", "v"), Ok(b"lo".to_vec()));
        close_provider_and_user(u1, p1);

        let (u2, p2) = open_provider(xuid2, scid2);
        assert_eq!(read_blob(p2, "config", "opts"), Ok(b"12345".to_vec()));
        close_provider_and_user(u2, p2);
    }
}

#[test]
fn loose_import_conflict_policies_fail_and_backup_and_replace() {
    let _lock = PERSIST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TestDir::new("loose-conflicts");
    let src_v1 = work.path().join("v1");
    let src_v2 = work.path().join("v2");
    let exp_v2 = work.path().join("exp_v2");
    let target = work.path().join("slot_a").join("gamesave");

    let scid = "00000000-0000-0000-0000-000000000333";
    let xuid = 0x0009_0000_0000_0010u64;

    // Seed target directly with v1 save.
    {
        let _g = enter_gamesave_root(Some(target.clone()));
        let (u, p) = open_provider(xuid, scid);
        assert_eq!(
            write_container_update(p, "slot", Some("V1"), &[("state", b"old-v1")], &[]),
            S_OK
        );
        close_provider_and_user(u, p);
    }
    let _ = &src_v1;

    // Build and export v2 save.
    {
        let _g = enter_gamesave_root(Some(src_v2.clone()));
        let (u, p) = open_provider(xuid, scid);
        assert_eq!(
            write_container_update(p, "slot", Some("V2"), &[("state", b"new-v2-data")], &[]),
            S_OK
        );
        close_provider_and_user(u, p);
    }
    export_loose_saves(&src_v2, &exp_v2).expect("export v2");

    // 1. FailIfNonEmpty refuses to clobber target.
    assert_eq!(
        import_loose_saves(&exp_v2, &target, ImportConflictPolicy::FailIfNonEmpty),
        Err(GameSaveExportError::TargetNonEmpty)
    );
    let still_v1 = browse_gamesave_root(&target).unwrap();
    assert_eq!(still_v1.partitions[0].containers[0].display_name, "V1");

    // 2. BackupAndReplace creates timestamped sibling backup and commits v2 atomically.
    let summary = import_loose_saves(&exp_v2, &target, ImportConflictPolicy::BackupAndReplace)
        .expect("backup and replace");
    assert!(summary.backup_created);
    let backup_name = summary
        .backup_dir_name
        .expect("backup sibling basename recorded");
    assert!(backup_name.starts_with("gamesave.backup-"));
    assert!(!backup_name.contains('/') && !backup_name.contains('\\'));

    let now_v2 = browse_gamesave_root(&target).unwrap();
    assert_eq!(now_v2.partitions[0].containers[0].display_name, "V2");
    assert_eq!(now_v2.used_bytes, b"new-v2-data".len() as u64);

    let backup_dir = target.parent().unwrap().join(&backup_name);
    let backed_up = browse_gamesave_root(&backup_dir).unwrap();
    assert_eq!(backed_up.partitions[0].containers[0].display_name, "V1");
    assert_eq!(backed_up.used_bytes, b"old-v1".len() as u64);
}

#[test]
fn loose_import_rejects_malformed_traversal_checksum_and_over_quota() {
    let work = TestDir::new("loose-rejections");
    let target = work.path().join("target_slot").join("gamesave");

    // Missing manifest.
    let empty_src = work.path().join("empty_src");
    fs::create_dir_all(&empty_src).unwrap();
    assert_eq!(
        import_loose_saves(&empty_src, &target, ImportConflictPolicy::FailIfNonEmpty),
        Err(GameSaveExportError::MissingManifest)
    );

    let write_case = |name: &str, manifest: &str, payload: Option<(&str, &[u8])>| -> PathBuf {
        let dir = work.path().join(name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join(LOOSE_EXPORT_MANIFEST_FILENAME), manifest).unwrap();
        if let Some((rel, bytes)) = payload {
            let p = dir.join(rel);
            if let Some(parent) = p.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            fs::write(p, bytes).unwrap();
        }
        dir
    };

    // Malformed JSON & duplicate keys.
    let bad_json = write_case("bad_json", "{not json", None);
    assert!(matches!(
        import_loose_saves(&bad_json, &target, ImportConflictPolicy::FailIfNonEmpty),
        Err(GameSaveExportError::MalformedManifest { .. })
    ));
    let dup_key = write_case(
        "dup_key",
        r#"{"schema_version":1,"schema_version":1,"format":"nyxia-loose-gamesave","partitions":[]}"#,
        None,
    );
    assert_eq!(
        import_loose_saves(&dup_key, &target, ImportConflictPolicy::FailIfNonEmpty),
        Err(GameSaveExportError::MalformedManifest {
            reason: "duplicate_json_key"
        })
    );

    // Unsupported schema_version.
    let bad_ver = write_case(
        "bad_ver",
        r#"{"schema_version":2,"format":"nyxia-loose-gamesave","partitions":[]}"#,
        None,
    );
    assert_eq!(
        import_loose_saves(&bad_ver, &target, ImportConflictPolicy::FailIfNonEmpty),
        Err(GameSaveExportError::UnsupportedSchemaVersion { version: 2 })
    );

    // Unsupported format.
    let bad_fmt = write_case(
        "bad_fmt",
        r#"{"schema_version":1,"format":"other-tool","partitions":[]}"#,
        None,
    );
    assert_eq!(
        import_loose_saves(&bad_fmt, &target, ImportConflictPolicy::FailIfNonEmpty),
        Err(GameSaveExportError::UnsupportedFormat)
    );

    // Container path traversal rejected.
    let bad_container = write_case(
        "bad_container",
        r#"{"schema_version":1,"format":"nyxia-loose-gamesave","partitions":[{"scid":"scid1","xuid":"0x1","containers":[{"name":"../escape","display_name":"Bad","last_modified_unix_secs":0,"blobs":[]}]}]}"#,
        None,
    );
    assert_eq!(
        import_loose_saves(
            &bad_container,
            &target,
            ImportConflictPolicy::FailIfNonEmpty
        ),
        Err(GameSaveExportError::InvalidContainerName)
    );

    // Empty and NUL-containing blob names are rejected.
    let empty_blob_name = write_case(
        "empty_blob_name",
        r#"{"schema_version":1,"format":"nyxia-loose-gamesave","partitions":[{"scid":"scid1","xuid":"0x1","containers":[{"name":"slot1","display_name":"S","last_modified_unix_secs":0,"blobs":[{"name":"","size_bytes":2,"file":"payloads/a.bin"}]}]}]}"#,
        Some(("payloads/a.bin", b"hi")),
    );
    assert_eq!(
        import_loose_saves(
            &empty_blob_name,
            &target,
            ImportConflictPolicy::FailIfNonEmpty
        ),
        Err(GameSaveExportError::InvalidBlobName)
    );
    let nul_blob_name = write_case(
        "nul_blob_name",
        r#"{"schema_version":1,"format":"nyxia-loose-gamesave","partitions":[{"scid":"scid1","xuid":"0x1","containers":[{"name":"slot1","display_name":"S","last_modified_unix_secs":0,"blobs":[{"name":"bad\u0000name","size_bytes":2,"file":"payloads/a.bin"}]}]}]}"#,
        Some(("payloads/a.bin", b"hi")),
    );
    assert_eq!(
        import_loose_saves(
            &nul_blob_name,
            &target,
            ImportConflictPolicy::FailIfNonEmpty
        ),
        Err(GameSaveExportError::InvalidBlobName)
    );

    // Payload file path traversal rejected (and outside file never read).
    fs::write(work.path().join("outside.bin"), b"secret").unwrap();
    let bad_payload_path = write_case(
        "bad_payload_path",
        r#"{"schema_version":1,"format":"nyxia-loose-gamesave","partitions":[{"scid":"scid1","xuid":"0x1","containers":[{"name":"slot1","display_name":"S","last_modified_unix_secs":0,"blobs":[{"name":"data","size_bytes":6,"file":"../outside.bin"}]}]}]}"#,
        None,
    );
    assert_eq!(
        import_loose_saves(
            &bad_payload_path,
            &target,
            ImportConflictPolicy::FailIfNonEmpty
        ),
        Err(GameSaveExportError::UnsafePayloadPath)
    );

    // Payload size mismatch rejected.
    let bad_size = write_case(
        "bad_size",
        r#"{"schema_version":1,"format":"nyxia-loose-gamesave","partitions":[{"scid":"scid1","xuid":"0x1","containers":[{"name":"slot1","display_name":"S","last_modified_unix_secs":0,"blobs":[{"name":"data","size_bytes":99,"file":"payloads/a.bin"}]}]}]}"#,
        Some(("payloads/a.bin", b"short")),
    );
    assert_eq!(
        import_loose_saves(&bad_size, &target, ImportConflictPolicy::FailIfNonEmpty),
        Err(GameSaveExportError::PayloadSizeMismatch)
    );

    // Payload SHA-256 mismatch rejected.
    let bad_sha = write_case(
        "bad_sha",
        r#"{"schema_version":1,"format":"nyxia-loose-gamesave","partitions":[{"scid":"scid1","xuid":"0x1","containers":[{"name":"slot1","display_name":"S","last_modified_unix_secs":0,"blobs":[{"name":"data","size_bytes":5,"sha256":"0000000000000000000000000000000000000000000000000000000000000000","file":"payloads/a.bin"}]}]}]}"#,
        Some(("payloads/a.bin", b"hello")),
    );
    assert_eq!(
        import_loose_saves(&bad_sha, &target, ImportConflictPolicy::FailIfNonEmpty),
        Err(GameSaveExportError::PayloadChecksumMismatch)
    );

    // Over-quota rejected before any payload read or target write.
    let over_quota_bytes = XGAMESAVE_DEFAULT_QUOTA_BYTES + 1;
    let over_quota_manifest = format!(
        r#"{{"schema_version":1,"format":"nyxia-loose-gamesave","partitions":[{{"scid":"scid1","xuid":"0x1","containers":[{{"name":"slot1","display_name":"Big","last_modified_unix_secs":0,"blobs":[{{"name":"huge","size_bytes":{over_quota_bytes},"file":"payloads/a.bin"}}]}}]}}]}}"#
    );
    let over_quota = write_case("over_quota", &over_quota_manifest, None);
    assert_eq!(
        import_loose_saves(&over_quota, &target, ImportConflictPolicy::FailIfNonEmpty),
        Err(GameSaveExportError::ContainerQuotaExceeded)
    );

    // Single-partition quota across multiple containers is rejected before any disk reads.
    let half_plus = (XGAMESAVE_DEFAULT_QUOTA_BYTES / 2) + 1024;
    let partition_over_manifest = format!(
        r#"{{"schema_version":1,"format":"nyxia-loose-gamesave","partitions":[{{"scid":"scid1","xuid":"0x1","containers":[{{"name":"c1","display_name":"C1","last_modified_unix_secs":0,"blobs":[{{"name":"b1","size_bytes":{half_plus},"file":"payloads/b1.bin"}}]}},{{"name":"c2","display_name":"C2","last_modified_unix_secs":0,"blobs":[{{"name":"b2","size_bytes":{half_plus},"file":"payloads/b2.bin"}}]}}]}}]}}"#
    );
    let partition_over = write_case("partition_over", &partition_over_manifest, None);
    assert_eq!(
        import_loose_saves(
            &partition_over,
            &target,
            ImportConflictPolicy::FailIfNonEmpty
        ),
        Err(GameSaveExportError::PartitionQuotaExceeded)
    );

    // Confirm none of the rejected imports created or touched the target directory.
    assert!(!target.exists());

    // Privacy check: error display strings never contain host temp path components.
    let marker_str = work.path().to_string_lossy();
    let sample_err = import_loose_saves(
        &bad_payload_path,
        &target,
        ImportConflictPolicy::FailIfNonEmpty,
    )
    .unwrap_err();
    let msg = format!("{sample_err} | {sample_err:?}");
    assert!(!msg.contains(marker_str.as_ref()));
    assert!(!msg.contains("loose-rejections"));
}

#[test]
fn loose_import_enforces_quota_per_partition_allowing_multi_partition_sum_above_single_quota() {
    let _lock = PERSIST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TestDir::new("loose-per-partition-quota");
    let src_root = work.path().join("src_gamesave");
    let export_dir = work.path().join("exported");
    let dst_root = work.path().join("dst_gamesave");
    let test_quota = 64u64;

    // Two distinct partitions each holding 50 bytes (<= 64 per partition, sum = 100 > 64).
    let scid_a = "00000000-0000-0000-0000-00000000a001";
    let scid_b = "00000000-0000-0000-0000-00000000b002";
    let xuid = 0x0009_0000_0000_0055u64;
    let payload_a = vec![0x11u8; 50];
    let payload_b = vec![0x22u8; 50];

    {
        let _g = enter_gamesave_root(Some(src_root.clone()));
        let (u1, p1) = open_provider(xuid, scid_a);
        assert_eq!(
            write_container_update(p1, "slot_a", Some("Title A"), &[("a", &payload_a)], &[]),
            S_OK
        );
        close_provider_and_user(u1, p1);

        let (u2, p2) = open_provider(xuid, scid_b);
        assert_eq!(
            write_container_update(p2, "slot_b", Some("Title B"), &[("b", &payload_b)], &[]),
            S_OK
        );
        close_provider_and_user(u2, p2);
    }

    let exported = export_loose_saves(&src_root, &export_dir).expect("export multi-partition");
    assert_eq!(exported.partition_count, 2);
    assert_eq!(exported.total_bytes, 100);

    // Multi-partition import succeeds under per-partition quota = 64 even though total = 100 > 64.
    let imported = super::export::import_loose_saves_with_quota(
        &export_dir,
        &dst_root,
        ImportConflictPolicy::FailIfNonEmpty,
        test_quota,
    )
    .expect("multi-partition import must enforce quota per partition");
    assert_eq!(imported.partition_count, 2);
    assert_eq!(imported.container_count, 2);
    assert_eq!(imported.total_bytes, 100);

    let inv = browse_gamesave_root(&dst_root).expect("browse imported multi-partition");
    assert_eq!(inv.partitions.len(), 2);
    assert_eq!(inv.used_bytes, 100);
    assert_eq!(inv.partitions[0].used_bytes, 50);
    assert_eq!(inv.partitions[1].used_bytes, 50);

    // Single partition holding two 40-byte containers (sum = 80 > 64) must still fail closed.
    let single_over_src = work.path().join("single_over_src");
    let single_over_exp = work.path().join("single_over_exp");
    let single_over_dst = work.path().join("single_over_dst");
    {
        let _g = enter_gamesave_root(Some(single_over_src.clone()));
        let (u, p) = open_provider(xuid, scid_a);
        assert_eq!(
            write_container_update(p, "c1", Some("C1"), &[("b1", &[0xAA; 40])], &[]),
            S_OK
        );
        assert_eq!(
            write_container_update(p, "c2", Some("C2"), &[("b2", &[0xBB; 40])], &[]),
            S_OK
        );
        close_provider_and_user(u, p);
    }
    export_loose_saves(&single_over_src, &single_over_exp).expect("export single over");
    assert_eq!(
        super::export::import_loose_saves_with_quota(
            &single_over_exp,
            &single_over_dst,
            ImportConflictPolicy::FailIfNonEmpty,
            test_quota,
        ),
        Err(GameSaveExportError::PartitionQuotaExceeded)
    );
    assert!(!single_over_dst.exists());
}
