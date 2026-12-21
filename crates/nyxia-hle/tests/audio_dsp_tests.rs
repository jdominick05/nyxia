//! Clean-room unit tests for `acphal.dll` shape context allocation,
//! `xapu.dll` session lifecycle, and `chad.dll` headless silent-DSP session
//! lifecycle.

use std::ffi::c_void;
use std::fs;
use std::mem::{offset_of, size_of};
use std::path::PathBuf;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use nyxia_hle::audio_dsp::{
    ACP_E_ALREADY_ALLOCATED, ACP_HAL_MESSAGE_BYTES, AcpHalObject, AcpHalShapeContexts,
    AcpHalSubmittedCommand, IAcpHalVtbl, MAX_ACP_HAL_QUEUE_LENGTH, MAX_ACP_HAL_RECENT_COMMANDS,
    MAX_SHAPE_CONTEXT_COUNT, MAX_XAPU_BASE_DATA_BYTES, MAX_XDSP_BASE_BUFFER_BYTES,
    SHAPE_CONTEXT_ALIGN_BYTES, SHAPE_CONTEXT_STRIDE_BYTES, SHAPE_CONTEXT_TYPE_COUNT,
    XAPU_CONNECT_OPTION_ENABLE_RESULT_READY_EVENT, XApuConnectInputParameters,
    XApuConnectOutputParameters, win64_acp_hal_allocate_shape_contexts, win64_acp_hal_create,
    win64_acp_hal_release_shape_contexts, win64_xapu_connect, win64_xapu_dequeue_result,
    win64_xapu_disconnect, win64_xapu_enqueue_command, win64_xapu_get_result_count,
    win64_xdsp_activate, win64_xdsp_connect_with_max_stream_limit, win64_xdsp_deactivate,
    win64_xdsp_disconnect, win64_xdsp_submit_command,
};
use nyxia_hle::dstorage::E_NOTIMPL;
use nyxia_hle::gdk::{E_FAIL, E_INVALIDARG, E_PENDING, E_POINTER, S_OK};
use nyxia_hle::{KernelContext, KernelGuard};
use nyxia_os::{default_clock, default_memory};
use nyxia_vfs::{LooseDirVfs, TitleVfs};

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("{prefix}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn enter_temp_kernel(temp: &TempDir) -> (Arc<KernelContext>, KernelGuard) {
    let vfs: Arc<dyn TitleVfs> = Arc::new(LooseDirVfs::open(&temp.0).expect("open temp vfs"));
    let kernel = KernelContext::new(vfs, Arc::from(default_memory()), Arc::from(default_clock()));
    let guard = KernelContext::enter(&kernel);
    (kernel, guard)
}

#[test]
fn acp_hal_and_xapu_abi_layouts() {
    assert_eq!(size_of::<AcpHalShapeContexts>(), 0x60);
    assert_eq!(offset_of!(AcpHalShapeContexts, counts), 0x00);
    assert_eq!(offset_of!(AcpHalShapeContexts, contexts), 0x18);
    assert_eq!(offset_of!(AcpHalShapeContexts, apu_contexts), 0x48);

    assert_eq!(size_of::<XApuConnectInputParameters>(), 24);
    assert_eq!(offset_of!(XApuConnectInputParameters, process_type), 0x00);
    assert_eq!(
        offset_of!(XApuConnectInputParameters, max_stream_count),
        0x04
    );
    assert_eq!(
        offset_of!(XApuConnectInputParameters, max_queued_commands_per_stream),
        0x08
    );
    assert_eq!(
        offset_of!(XApuConnectInputParameters, base_data_length),
        0x0C
    );
    assert_eq!(
        offset_of!(XApuConnectInputParameters, max_frame_count_per_output),
        0x10
    );
    assert_eq!(offset_of!(XApuConnectInputParameters, options), 0x14);

    assert_eq!(size_of::<XApuConnectOutputParameters>(), 16);
    assert_eq!(offset_of!(XApuConnectOutputParameters, base_data), 0x00);
    assert_eq!(
        offset_of!(XApuConnectOutputParameters, result_ready_event),
        0x08
    );
}

#[test]
fn acp_hal_allocate_and_release_xma_only_shape_contexts() {
    let mut ctx = AcpHalShapeContexts {
        counts: [0, 0, 0, 0, 350, 0],
        contexts: [0xDEADusize as *mut c_void; SHAPE_CONTEXT_TYPE_COUNT],
        apu_contexts: [0xBEEF; SHAPE_CONTEXT_TYPE_COUNT],
    };

    unsafe {
        // Callers with `counts[1] == 0` and non-zero XMA count must succeed.
        assert_eq!(win64_acp_hal_allocate_shape_contexts(&mut ctx), S_OK);
        for i in 0..4 {
            assert!(ctx.contexts[i].is_null(), "slot {i} should be null");
            assert_eq!(ctx.apu_contexts[i], 0, "apu slot {i} should be 0");
        }
        assert!(ctx.contexts[5].is_null(), "slot 5 should be null");
        assert_eq!(ctx.apu_contexts[5], 0, "apu slot 5 should be 0");

        let slot4 = ctx.contexts[4] as *mut u8;
        assert!(!slot4.is_null());
        assert_eq!((slot4 as usize) % SHAPE_CONTEXT_ALIGN_BYTES, 0);
        assert_ne!(ctx.apu_contexts[4], 0);
        assert_eq!(
            (ctx.apu_contexts[4] as usize) % SHAPE_CONTEXT_ALIGN_BYTES,
            0
        );

        let expected_len = 350 * SHAPE_CONTEXT_STRIDE_BYTES;
        let buf = std::slice::from_raw_parts_mut(slot4, expected_len);
        assert!(
            buf.iter().all(|&b| b == 0),
            "allocated memory must be zeroed"
        );

        // Exercise full 350 * 64-byte XMA region.
        let write_len = 350 * 64;
        for (idx, byte) in buf[..write_len].iter_mut().enumerate() {
            *byte = (idx & 0xFF) as u8;
        }
        assert_eq!(buf[write_len - 1], ((write_len - 1) & 0xFF) as u8);

        // Double-allocate must fail without modifying or leaking live slots.
        let saved_ptr = ctx.contexts[4];
        let saved_apu = ctx.apu_contexts[4];
        assert_eq!(
            win64_acp_hal_allocate_shape_contexts(&mut ctx),
            ACP_E_ALREADY_ALLOCATED
        );
        assert_eq!(ctx.contexts[4], saved_ptr);
        assert_eq!(ctx.apu_contexts[4], saved_apu);

        assert_eq!(win64_acp_hal_release_shape_contexts(&mut ctx), S_OK);
        for i in 0..SHAPE_CONTEXT_TYPE_COUNT {
            assert!(ctx.contexts[i].is_null(), "slot {i} should be nulled");
            assert_eq!(ctx.apu_contexts[i], 0, "apu slot {i} should be zeroed");
        }

        // Double-release is a safe no-op.
        assert_eq!(win64_acp_hal_release_shape_contexts(&mut ctx), S_OK);
    }
}

#[test]
fn acp_hal_allocate_multiple_shape_counts() {
    let mut ctx = AcpHalShapeContexts {
        counts: [1, 4, 0, 16, 64, 2],
        contexts: [ptr::null_mut(); SHAPE_CONTEXT_TYPE_COUNT],
        apu_contexts: [0; SHAPE_CONTEXT_TYPE_COUNT],
    };

    unsafe {
        assert_eq!(win64_acp_hal_allocate_shape_contexts(&mut ctx), S_OK);
        let mut prev_apu = 0u32;
        for (i, &count) in ctx.counts.iter().enumerate() {
            if count == 0 {
                assert!(ctx.contexts[i].is_null());
                assert_eq!(ctx.apu_contexts[i], 0);
            } else {
                let p = ctx.contexts[i] as *mut u8;
                assert!(!p.is_null());
                assert_eq!((p as usize) % SHAPE_CONTEXT_ALIGN_BYTES, 0);
                assert_ne!(ctx.apu_contexts[i], 0);
                assert_ne!(ctx.apu_contexts[i], prev_apu);
                assert_eq!(
                    (ctx.apu_contexts[i] as usize) % SHAPE_CONTEXT_ALIGN_BYTES,
                    0
                );
                prev_apu = ctx.apu_contexts[i];
                let len = (count as usize) * SHAPE_CONTEXT_STRIDE_BYTES;
                assert!(std::slice::from_raw_parts(p, len).iter().all(|&b| b == 0));
            }
        }
        assert_eq!(win64_acp_hal_release_shape_contexts(&mut ctx), S_OK);
        assert!(ctx.contexts.iter().all(|p| p.is_null()));
        assert!(ctx.apu_contexts.iter().all(|&a| a == 0));
    }
}

#[test]
fn acp_hal_shape_contexts_validation() {
    unsafe {
        assert_eq!(
            win64_acp_hal_allocate_shape_contexts(ptr::null_mut()),
            E_POINTER
        );
        assert_eq!(
            win64_acp_hal_release_shape_contexts(ptr::null_mut()),
            E_POINTER
        );

        let sentinel = 0x1234usize as *mut c_void;
        let mut oversized = AcpHalShapeContexts {
            counts: [1, 0, 0, 0, MAX_SHAPE_CONTEXT_COUNT + 1, 0],
            contexts: [sentinel; SHAPE_CONTEXT_TYPE_COUNT],
            apu_contexts: [0x55; SHAPE_CONTEXT_TYPE_COUNT],
        };
        assert_eq!(
            win64_acp_hal_allocate_shape_contexts(&mut oversized),
            E_INVALIDARG
        );
        // Existing fields must remain untouched on validation failure.
        assert_eq!(oversized.contexts[0], sentinel);
        assert_eq!(oversized.apu_contexts[0], 0x55);
    }
}

#[test]
fn xapu_session_lifecycle_and_validation() {
    unsafe {
        // Null output handle pointer.
        assert_eq!(
            win64_xapu_connect(ptr::null(), ptr::null_mut(), ptr::null_mut()),
            E_POINTER
        );

        // Oversized base_data_length is rejected before allocating.
        let bad_input = XApuConnectInputParameters {
            process_type: 0,
            max_stream_count: 1,
            max_queued_commands_per_stream: 4,
            base_data_length: MAX_XAPU_BASE_DATA_BYTES + 1,
            max_frame_count_per_output: 256,
            options: 0,
        };
        let mut bad_output = XApuConnectOutputParameters {
            base_data: 0x1111usize as *mut c_void,
            result_ready_event: 0x2222,
        };
        let mut bad_handle: *mut c_void = 0x3333usize as *mut c_void;
        assert_eq!(
            win64_xapu_connect(&bad_input, &mut bad_output, &mut bad_handle),
            E_INVALIDARG
        );
        assert!(bad_handle.is_null());
        assert!(bad_output.base_data.is_null());
        assert_eq!(bad_output.result_ready_event, 0);

        // Connect with zero-initialized output struct and non-zero base_data_length.
        let input = XApuConnectInputParameters {
            process_type: 1,
            max_stream_count: 4,
            max_queued_commands_per_stream: 8,
            base_data_length: 1024,
            max_frame_count_per_output: 256,
            options: 0,
        };
        let mut output = XApuConnectOutputParameters {
            base_data: ptr::null_mut(),
            result_ready_event: 0,
        };
        let mut handle: *mut c_void = 0x1234usize as *mut c_void;

        assert_eq!(win64_xapu_connect(&input, &mut output, &mut handle), S_OK);
        assert!(!handle.is_null());
        assert!(!output.base_data.is_null());
        assert_eq!(output.result_ready_event, 0);
        let base_slice = std::slice::from_raw_parts_mut(output.base_data as *mut u8, 1024);
        assert!(base_slice.iter().all(|&b| b == 0));
        base_slice[0] = 0x42;
        base_slice[1023] = 0x99;

        // Enqueue validates handle & pointer, then returns honest E_NOTIMPL.
        let cmd = [0x11u8, 0x22, 0x33, 0x44];
        let bogus = 0xDEAD_BEEFusize as *mut c_void;
        assert_eq!(
            win64_xapu_enqueue_command(ptr::null_mut(), cmd.as_ptr() as *const c_void),
            E_INVALIDARG
        );
        assert_eq!(
            win64_xapu_enqueue_command(bogus, cmd.as_ptr() as *const c_void),
            E_INVALIDARG
        );
        assert_eq!(win64_xapu_enqueue_command(handle, ptr::null()), E_POINTER);
        assert_eq!(
            win64_xapu_enqueue_command(handle, cmd.as_ptr() as *const c_void),
            E_NOTIMPL
        );
        // Exercise past the per-process trace limit (64) without failing.
        for _ in 0..70 {
            assert_eq!(
                win64_xapu_enqueue_command(handle, cmd.as_ptr() as *const c_void),
                E_NOTIMPL
            );
        }

        // GetResultCount returns u32 count directly and never dereferences options.
        assert_eq!(win64_xapu_get_result_count(ptr::null_mut(), 0), 0);
        assert_eq!(win64_xapu_get_result_count(ptr::null_mut(), 0xDEAD_BEEF), 0);
        assert_eq!(win64_xapu_get_result_count(bogus, 0), 0);
        assert_eq!(win64_xapu_get_result_count(bogus, 1), 0);
        assert_eq!(win64_xapu_get_result_count(handle, 0), 0);
        assert_eq!(win64_xapu_get_result_count(handle, 1), 0);
        assert_eq!(win64_xapu_get_result_count(handle, 0xDEAD_BEEF), 0);
        assert_eq!(win64_xapu_get_result_count(handle, u32::MAX), 0);

        // DequeueResult validates handle/pointer, leaves caller buffer untouched,
        // and returns failing E_PENDING on empty queue.
        let mut result_buf = [0xAAu8; 16];
        assert_eq!(
            win64_xapu_dequeue_result(ptr::null_mut(), result_buf.as_mut_ptr() as *mut c_void),
            E_INVALIDARG
        );
        assert_eq!(
            win64_xapu_dequeue_result(bogus, result_buf.as_mut_ptr() as *mut c_void),
            E_INVALIDARG
        );
        assert_eq!(
            win64_xapu_dequeue_result(handle, ptr::null_mut()),
            E_POINTER
        );
        let hr = win64_xapu_dequeue_result(handle, result_buf.as_mut_ptr() as *mut c_void);
        assert_eq!(hr, E_PENDING);
        assert!(hr < 0);
        assert!(result_buf.iter().all(|&b| b == 0xAA));

        // Invalid and null handles are rejected.
        assert_eq!(win64_xapu_disconnect(ptr::null_mut()), E_INVALIDARG);
        assert_eq!(win64_xapu_disconnect(bogus), E_INVALIDARG);

        // Disconnect frees base_data and rejects double-disconnect and post-disconnect calls.
        assert_eq!(win64_xapu_disconnect(handle), S_OK);
        assert_eq!(win64_xapu_disconnect(handle), E_INVALIDARG);
        assert_eq!(
            win64_xapu_enqueue_command(handle, cmd.as_ptr() as *const c_void),
            E_INVALIDARG
        );
        assert_eq!(win64_xapu_get_result_count(handle, 0), 0);
        assert_eq!(win64_xapu_get_result_count(handle, 0xDEAD_BEEF), 0);
        assert_eq!(
            win64_xapu_dequeue_result(handle, result_buf.as_mut_ptr() as *mut c_void),
            E_INVALIDARG
        );
        assert!(result_buf.iter().all(|&b| b == 0xAA));
    }
}

#[test]
fn xapu_connect_result_ready_event_closes_on_owning_kernel() {
    let temp1 = TempDir::new("nyxia_xapu_event_owner");
    let temp2 = TempDir::new("nyxia_xapu_event_other");
    let (kernel1, guard1) = enter_temp_kernel(&temp1);

    let input = XApuConnectInputParameters {
        process_type: 0,
        max_stream_count: 1,
        max_queued_commands_per_stream: 1,
        base_data_length: 0,
        max_frame_count_per_output: 128,
        options: XAPU_CONNECT_OPTION_ENABLE_RESULT_READY_EVENT,
    };

    let (handle, ev) = unsafe {
        let mut output = XApuConnectOutputParameters {
            base_data: ptr::null_mut(),
            result_ready_event: 0,
        };
        let mut h: *mut c_void = ptr::null_mut();
        assert_eq!(win64_xapu_connect(&input, &mut output, &mut h), S_OK);
        assert!(!h.is_null());
        assert!(output.base_data.is_null());
        assert_ne!(output.result_ready_event, 0);
        let ev = output.result_ready_event as u64;
        assert!(kernel1.set_event(ev).is_ok());
        assert!(kernel1.reset_event(ev).is_ok());
        (h, ev)
    };
    drop(guard1);

    // Disconnect while a different KernelContext is current; owning kernel1's event must close.
    let (_kernel2, _guard2) = enter_temp_kernel(&temp2);
    unsafe {
        assert_eq!(win64_xapu_disconnect(handle), S_OK);
    }
    assert!(kernel1.set_event(ev).is_err());
}

#[test]
fn xapu_connect_without_kernel_context_leaves_event_zero() {
    let input = XApuConnectInputParameters {
        process_type: 0,
        max_stream_count: 1,
        max_queued_commands_per_stream: 1,
        base_data_length: 0,
        max_frame_count_per_output: 128,
        options: XAPU_CONNECT_OPTION_ENABLE_RESULT_READY_EVENT,
    };
    let mut output = XApuConnectOutputParameters {
        base_data: ptr::null_mut(),
        result_ready_event: 0xBEEF,
    };
    let mut handle: *mut c_void = ptr::null_mut();

    unsafe {
        assert_eq!(win64_xapu_connect(&input, &mut output, &mut handle), S_OK);
        assert!(!handle.is_null());
        assert!(output.base_data.is_null());
        assert_eq!(output.result_ready_event, 0);
        assert_eq!(win64_xapu_disconnect(handle), S_OK);
    }
}

#[test]
fn acp_hal_vtbl_abi_layout() {
    assert_eq!(size_of::<IAcpHalVtbl>(), 6 * size_of::<usize>());
    assert_eq!(offset_of!(IAcpHalVtbl, connect), 0x00);
    assert_eq!(offset_of!(IAcpHalVtbl, disconnect), 0x08);
    assert_eq!(offset_of!(IAcpHalVtbl, submit_command), 0x10);
    assert_eq!(offset_of!(IAcpHalVtbl, pop_message), 0x18);
    assert_eq!(offset_of!(IAcpHalVtbl, get_num_messages), 0x20);
    assert_eq!(offset_of!(IAcpHalVtbl, release), 0x28);
    assert_eq!(offset_of!(AcpHalObject, lp_vtbl), 0x00);
}

#[test]
fn acp_hal_create_lifecycle_and_validation() {
    unsafe {
        // Null out-pointer is rejected.
        assert_eq!(win64_acp_hal_create(ptr::null_mut()), E_POINTER);

        let mut raw: *mut c_void = 0xDEADusize as *mut c_void;
        assert_eq!(win64_acp_hal_create(&mut raw), S_OK);
        assert!(!raw.is_null());

        let obj = raw.cast::<AcpHalObject>();
        let vtbl = &*(*obj).lp_vtbl;

        // Null `this` guards across all 6 slots.
        assert_eq!((vtbl.connect)(ptr::null_mut(), 16, 16), E_INVALIDARG);
        assert_eq!((vtbl.disconnect)(ptr::null_mut()), E_INVALIDARG);
        assert_eq!(
            (vtbl.submit_command)(ptr::null_mut(), 1, 0x0123_4567_89AB_CDEF, 0, ptr::null(), 0),
            E_INVALIDARG
        );
        let mut msg_buf = [0xAAu8; ACP_HAL_MESSAGE_BYTES];
        assert!(!(vtbl.pop_message)(
            ptr::null_mut(),
            msg_buf.as_mut_ptr().cast()
        ));
        assert_eq!((vtbl.get_num_messages)(ptr::null_mut()), 0);
        assert_eq!((vtbl.release)(ptr::null_mut()), 0);

        // Disconnect and SubmitCommand while disconnected fail cleanly.
        assert!(!(*obj).is_connected());
        assert_eq!((vtbl.disconnect)(raw), E_FAIL);
        assert_eq!((vtbl.submit_command)(raw, 1, 1, 0, ptr::null(), 0), E_FAIL);
        assert_eq!((*obj).submitted_commands(), 0);

        // Invalid queue lengths rejected without transitioning to connected.
        assert_eq!((vtbl.connect)(raw, 0, 16), E_INVALIDARG);
        assert_eq!(
            (vtbl.connect)(raw, MAX_ACP_HAL_QUEUE_LENGTH + 1, 16),
            E_INVALIDARG
        );
        assert_eq!(
            (vtbl.connect)(raw, 16, MAX_ACP_HAL_QUEUE_LENGTH + 1),
            E_INVALIDARG
        );
        assert!(!(*obj).is_connected());

        // Connect with zero message queue length is valid per public docs.
        assert_eq!((vtbl.connect)(raw, 64, 0), S_OK);
        assert!((*obj).is_connected());
        assert_eq!((*obj).command_queue_capacity(), 64);
        assert_eq!((*obj).message_queue_capacity(), 0);
        // Double-connect returns E_FAIL (matching Disconnect's no-guess policy).
        assert_eq!((vtbl.connect)(raw, 64, 32), E_FAIL);
        assert_eq!((*obj).command_queue_capacity(), 64);
        assert_eq!((*obj).message_queue_capacity(), 0);
        assert_eq!((vtbl.disconnect)(raw), S_OK);
        assert!(!(*obj).is_connected());

        // Reconnect with small capacity to verify bounded ring eviction and silent-sink retirement.
        assert_eq!((vtbl.connect)(raw, 4, 32), S_OK);
        assert_eq!((*obj).command_queue_capacity(), 4);
        assert_eq!((*obj).message_queue_capacity(), 32);

        // SubmitCommand preserves 64-bit command_id, records has_data, and returns S_OK.
        let payload = [0x11u8, 0x22, 0x33, 0x44];
        assert_eq!(
            (vtbl.submit_command)(
                raw,
                1,
                0xDEAD_BEEF_CAFE_BABEu64,
                42,
                payload.as_ptr().cast(),
                0x4000_0100,
            ),
            S_OK
        );
        assert_eq!((vtbl.submit_command)(raw, 2, 11, 1, ptr::null(), 0), S_OK);
        assert_eq!((*obj).submitted_commands(), 2);
        assert_eq!(
            (*obj).recent_commands(),
            vec![
                AcpHalSubmittedCommand {
                    command_type: 1,
                    command_id: 0xDEAD_BEEF_CAFE_BABEu64,
                    audio_frame: 42,
                    has_data: true,
                    notification_apu_addr: 0x4000_0100,
                },
                AcpHalSubmittedCommand {
                    command_type: 2,
                    command_id: 11,
                    audio_frame: 1,
                    has_data: false,
                    notification_apu_addr: 0,
                },
            ]
        );

        // Submitting beyond queue capacity succeeds in silent-sink mode and bounds the ring buffer.
        for i in 0..10u64 {
            assert_eq!(
                (vtbl.submit_command)(raw, 3, 100 + i, 200 + i as u32, ptr::null(), 0),
                S_OK
            );
        }
        assert_eq!((*obj).submitted_commands(), 12);
        let recent = (*obj).recent_commands();
        assert_eq!(recent.len(), 4);
        assert_eq!(recent[0].command_id, 106);
        assert_eq!(recent[3].command_id, 109);

        // GetNumMessages takes no out-pointer and returns 0 directly.
        assert_eq!((vtbl.get_num_messages)(raw), 0);

        // PopMessage returns false on null output and empty queue, leaving buffer intact.
        assert!(!(vtbl.pop_message)(raw, ptr::null_mut()));
        assert!(!(vtbl.pop_message)(raw, msg_buf.as_mut_ptr().cast()));
        assert!(msg_buf.iter().all(|&b| b == 0xAA));

        // Disconnect resets state and rejects subsequent submit/disconnect calls.
        assert_eq!((vtbl.disconnect)(raw), S_OK);
        assert!(!(*obj).is_connected());
        assert_eq!((*obj).command_queue_capacity(), 0);
        assert_eq!((*obj).message_queue_capacity(), 0);
        assert_eq!((*obj).submitted_commands(), 0);
        assert!((*obj).recent_commands().is_empty());
        assert_eq!((vtbl.submit_command)(raw, 1, 12, 0, ptr::null(), 0), E_FAIL);
        assert_eq!((vtbl.disconnect)(raw), E_FAIL);

        // Large capacity ring buffer is capped at MAX_ACP_HAL_RECENT_COMMANDS.
        assert_eq!((vtbl.connect)(raw, MAX_ACP_HAL_QUEUE_LENGTH, 0), S_OK);
        let total = (MAX_ACP_HAL_RECENT_COMMANDS as u64) + 50;
        for i in 0..total {
            assert_eq!(
                (vtbl.submit_command)(raw, 7, i, i as u32, ptr::null(), 0),
                S_OK
            );
        }
        assert_eq!((*obj).submitted_commands(), total);
        let capped = (*obj).recent_commands();
        assert_eq!(capped.len(), MAX_ACP_HAL_RECENT_COMMANDS);
        assert_eq!(capped[0].command_id, 50);
        assert_eq!(
            capped[MAX_ACP_HAL_RECENT_COMMANDS - 1].command_id,
            total - 1
        );
        assert_eq!((vtbl.disconnect)(raw), S_OK);

        // Assumed slot-5 teardown transitions refcount 1 -> 0 and frees the object.
        assert_eq!((vtbl.release)(raw), 0);
    }
}

#[test]
fn xdsp_connect_uses_six_arg_win64_abi_and_validates_inputs() {
    unsafe {
        // Null pp_dsp returns E_POINTER cleanly.
        assert_eq!(
            win64_xdsp_connect_with_max_stream_limit(
                ptr::null_mut(),
                0x60000,
                30,
                128,
                1,
                ptr::null_mut(),
            ),
            E_POINTER
        );

        // Misaligned non-null pp_dsp is not written and returns E_POINTER cleanly.
        #[repr(align(8))]
        struct AlignedBuf([u8; 16]);
        let mut aligned_buf = AlignedBuf([0xAAu8; 16]);
        let misaligned = aligned_buf.0.as_mut_ptr().add(1).cast::<*mut c_void>();
        assert!(!misaligned.is_aligned());
        assert_eq!(
            win64_xdsp_connect_with_max_stream_limit(
                ptr::null_mut(),
                0x60000,
                30,
                128,
                1,
                misaligned,
            ),
            E_POINTER
        );
        assert!(aligned_buf.0.iter().all(|&b| b == 0xAA));

        // Non-zero base_buffer_length with null base_buffer zeroes *pp_dsp and returns E_INVALIDARG.
        let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        assert_eq!(
            win64_xdsp_connect_with_max_stream_limit(
                ptr::null_mut(),
                0x60000,
                30,
                128,
                1,
                &mut out,
            ),
            E_INVALIDARG
        );
        assert!(out.is_null());

        // Oversized base_buffer_length zeroes *pp_dsp and returns E_INVALIDARG even with non-null base_buffer.
        out = 0xDEAD_BEEFusize as *mut c_void;
        let sentinel_buf = 0x1000usize as *mut c_void;
        assert_eq!(
            win64_xdsp_connect_with_max_stream_limit(
                sentinel_buf,
                MAX_XDSP_BASE_BUFFER_BYTES + 1,
                30,
                128,
                1,
                &mut out,
            ),
            E_INVALIDARG
        );
        assert!(out.is_null());

        // Boundary base_buffer_length with unmapped sentinel base_buffer succeeds without dereferencing it.
        out = 0xCAFE_BABEusize as *mut c_void;
        assert_eq!(
            win64_xdsp_connect_with_max_stream_limit(
                sentinel_buf,
                MAX_XDSP_BASE_BUFFER_BYTES,
                30,
                128,
                1,
                &mut out,
            ),
            S_OK
        );
        assert!(!out.is_null());
        assert_eq!(win64_xdsp_disconnect(out), S_OK);
    }
}

#[test]
fn xdsp_silent_dsp_session_lifecycle_and_validation() {
    unsafe {
        let bogus = 0xDEAD_BEEFusize as *mut c_void;
        let sentinel = 0x1000usize as *mut c_void;

        // Null and unknown handles are rejected across all lifecycle entry points.
        for bad in [ptr::null_mut(), bogus] {
            assert_eq!(win64_xdsp_activate(bad, 0, 0, 0), E_INVALIDARG);
            assert_eq!(win64_xdsp_deactivate(bad), E_INVALIDARG);
            assert_eq!(win64_xdsp_submit_command(bad, sentinel), E_INVALIDARG);
            assert_eq!(win64_xdsp_disconnect(bad), E_INVALIDARG);
        }

        // Two concurrent sessions yield distinct opaque non-null handles.
        let mut h1: *mut c_void = 0x1234usize as *mut c_void;
        let mut h2: *mut c_void = 0x5678usize as *mut c_void;
        assert_eq!(
            win64_xdsp_connect_with_max_stream_limit(ptr::null_mut(), 0, 0, 16, 0, &mut h1),
            S_OK
        );
        assert_eq!(
            win64_xdsp_connect_with_max_stream_limit(sentinel, 0x60000, 30, 128, 1, &mut h2),
            S_OK
        );
        assert!(!h1.is_null());
        assert!(!h2.is_null());
        assert_ne!(h1, h2);

        // Deactivate before Activate fails with E_FAIL (active_count == 0).
        assert_eq!(win64_xdsp_deactivate(h1), E_FAIL);

        // SubmitCommand accepts control/setup commands on any connected session,
        // rejects null p_command unconditionally with E_POINTER, and never dereferences p_command.
        assert_eq!(win64_xdsp_submit_command(h1, ptr::null()), E_POINTER);
        assert_eq!(win64_xdsp_submit_command(h1, sentinel), S_OK);

        // Activation is reference-counted: multiple Activate calls must be matched by Deactivate.
        assert_eq!(win64_xdsp_activate(h1, 0x2000, 0x3000, 0x4000), S_OK);
        assert_eq!(win64_xdsp_activate(h1, 0, 0, 0), S_OK);
        assert_eq!(win64_xdsp_deactivate(h1), S_OK);
        assert_eq!(win64_xdsp_deactivate(h1), S_OK);
        assert_eq!(win64_xdsp_deactivate(h1), E_FAIL);

        assert_eq!(win64_xdsp_activate(h2, 0, 0, 0), S_OK);

        // Exercise past the per-process trace limit (64) without failing.
        for _ in 0..70 {
            assert_eq!(win64_xdsp_activate(h1, 0, 0, 0), S_OK);
            assert_eq!(win64_xdsp_submit_command(h1, sentinel), S_OK);
        }

        // Disconnecting h1 invalidates only h1; double-disconnect and post-disconnect calls fail.
        assert_eq!(win64_xdsp_disconnect(h1), S_OK);
        assert_eq!(win64_xdsp_disconnect(h1), E_INVALIDARG);
        assert_eq!(win64_xdsp_activate(h1, 0, 0, 0), E_INVALIDARG);
        assert_eq!(win64_xdsp_deactivate(h1), E_INVALIDARG);
        assert_eq!(win64_xdsp_submit_command(h1, sentinel), E_INVALIDARG);

        // h2 remains live and usable until disconnected.
        assert_eq!(win64_xdsp_submit_command(h2, sentinel), S_OK);
        assert_eq!(win64_xdsp_deactivate(h2), S_OK);
        assert_eq!(win64_xdsp_deactivate(h2), E_FAIL);
        assert_eq!(win64_xdsp_disconnect(h2), S_OK);
        assert_eq!(win64_xdsp_disconnect(h2), E_INVALIDARG);
    }
}
