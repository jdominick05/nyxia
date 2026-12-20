//! Clean-room unit tests for `acphal.dll` shape context allocation and
//! `xapu.dll` session lifecycle.

use std::ffi::c_void;
use std::fs;
use std::mem::{offset_of, size_of};
use std::path::PathBuf;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use nyxia_hle::audio_dsp::{
    AcpHalShapeContexts, MAX_SHAPE_CONTEXT_COUNT, SHAPE_CONTEXT_ALIGN_BYTES,
    SHAPE_CONTEXT_STRIDE_BYTES, SHAPE_CONTEXT_TYPE_COUNT,
    XAPU_CONNECT_OPTION_ENABLE_RESULT_READY_EVENT, XApuConnectInputParameters,
    XApuConnectOutputParameters, win64_acp_hal_allocate_shape_contexts,
    win64_acp_hal_release_shape_contexts, win64_xapu_connect, win64_xapu_dequeue_result,
    win64_xapu_disconnect, win64_xapu_enqueue_command, win64_xapu_get_result_count,
};
use nyxia_hle::gdk::{E_INVALIDARG, E_POINTER, S_OK};
use nyxia_hle::{KernelContext, KernelGuard};
use nyxia_os::{default_clock, default_memory};
use nyxia_vfs::{LooseDirVfs, TitleVfs};

const S_FALSE: i32 = 1;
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
fn acp_hal_shape_contexts_abi_layout() {
    assert_eq!(size_of::<AcpHalShapeContexts>(), 0x48);
    assert_eq!(offset_of!(AcpHalShapeContexts, counts), 0x00);
    assert_eq!(offset_of!(AcpHalShapeContexts, contexts), 0x18);
    assert_eq!(size_of::<XApuConnectInputParameters>(), 0x08);
    assert_eq!(size_of::<XApuConnectOutputParameters>(), 0x10);
    assert_eq!(
        offset_of!(XApuConnectOutputParameters, result_ready_event),
        0x08
    );
}

#[test]
fn acp_hal_allocate_and_release_shape_contexts() {
    let mut ctx = AcpHalShapeContexts {
        counts: [0, 0, 0, 0, 350, 0],
        contexts: [0xDEADusize as *mut c_void; SHAPE_CONTEXT_TYPE_COUNT],
    };

    unsafe {
        assert_eq!(win64_acp_hal_allocate_shape_contexts(&mut ctx), S_OK);
        for i in 0..4 {
            assert!(ctx.contexts[i].is_null(), "slot {i} should be null");
        }
        assert!(ctx.contexts[5].is_null(), "slot 5 should be null");

        let slot4 = ctx.contexts[4] as *mut u8;
        assert!(!slot4.is_null());
        assert_eq!((slot4 as usize) % SHAPE_CONTEXT_ALIGN_BYTES, 0);

        let expected_len = 350 * SHAPE_CONTEXT_STRIDE_BYTES;
        let buf = std::slice::from_raw_parts_mut(slot4, expected_len);
        assert!(
            buf.iter().all(|&b| b == 0),
            "allocated memory must be zeroed"
        );

        // Exercise full 350 * 64-byte XMA region (and full allocated stride).
        let write_len = 350 * 64;
        for (idx, byte) in buf[..write_len].iter_mut().enumerate() {
            *byte = (idx & 0xFF) as u8;
        }
        assert_eq!(buf[write_len - 1], ((write_len - 1) & 0xFF) as u8);

        assert_eq!(win64_acp_hal_release_shape_contexts(&mut ctx), S_OK);
        for i in 0..SHAPE_CONTEXT_TYPE_COUNT {
            assert!(ctx.contexts[i].is_null(), "slot {i} should be nulled");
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
    };

    unsafe {
        assert_eq!(win64_acp_hal_allocate_shape_contexts(&mut ctx), S_OK);
        for (i, &count) in ctx.counts.iter().enumerate() {
            if count == 0 {
                assert!(ctx.contexts[i].is_null());
            } else {
                let p = ctx.contexts[i] as *mut u8;
                assert!(!p.is_null());
                assert_eq!((p as usize) % SHAPE_CONTEXT_ALIGN_BYTES, 0);
                let len = (count as usize) * SHAPE_CONTEXT_STRIDE_BYTES;
                assert!(std::slice::from_raw_parts(p, len).iter().all(|&b| b == 0));
            }
        }
        assert_eq!(win64_acp_hal_release_shape_contexts(&mut ctx), S_OK);
        assert!(ctx.contexts.iter().all(|p| p.is_null()));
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
        };
        assert_eq!(
            win64_acp_hal_allocate_shape_contexts(&mut oversized),
            E_INVALIDARG
        );
        // Existing fields must remain untouched on validation failure.
        assert_eq!(oversized.contexts[0], sentinel);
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

        let input = XApuConnectInputParameters {
            size: size_of::<XApuConnectInputParameters>() as u32,
            options: 0,
        };
        let mut output = XApuConnectOutputParameters {
            size: size_of::<XApuConnectOutputParameters>() as u32,
            _pad: 0,
            result_ready_event: 0xABCD,
        };
        let mut handle: *mut c_void = 0x1234usize as *mut c_void;

        assert_eq!(win64_xapu_connect(&input, &mut output, &mut handle), S_OK);
        assert!(!handle.is_null());
        assert_eq!(output.result_ready_event, 0);

        // Enqueue validation and success.
        let cmd = [0x11u8, 0x22, 0x33, 0x44];
        assert_eq!(
            win64_xapu_enqueue_command(handle, ptr::null(), 4),
            E_POINTER
        );
        assert_eq!(win64_xapu_enqueue_command(handle, ptr::null(), 0), S_OK);
        assert_eq!(
            win64_xapu_enqueue_command(handle, cmd.as_ptr() as *const c_void, cmd.len() as u32),
            S_OK
        );

        // GetResultCount validation and success.
        assert_eq!(
            win64_xapu_get_result_count(handle, ptr::null_mut()),
            E_POINTER
        );
        let mut count = 99u32;
        assert_eq!(win64_xapu_get_result_count(handle, &mut count), S_OK);
        assert_eq!(count, 0);

        // DequeueResult zeroes caller buffer and returns non-failing S_FALSE.
        assert_eq!(
            win64_xapu_dequeue_result(handle, ptr::null_mut(), 8),
            E_POINTER
        );
        let mut result_buf = [0xAAu8; 16];
        let hr = win64_xapu_dequeue_result(
            handle,
            result_buf.as_mut_ptr() as *mut c_void,
            result_buf.len() as u32,
        );
        assert_eq!(hr, S_FALSE);
        assert!(hr >= 0);
        assert!(result_buf.iter().all(|&b| b == 0));

        // Invalid and null handles are rejected.
        let bogus = 0xDEAD_BEEFusize as *mut c_void;
        assert_eq!(
            win64_xapu_enqueue_command(bogus, cmd.as_ptr() as *const c_void, 4),
            E_INVALIDARG
        );
        assert_eq!(win64_xapu_get_result_count(bogus, &mut count), E_INVALIDARG);
        assert_eq!(
            win64_xapu_dequeue_result(bogus, result_buf.as_mut_ptr() as *mut c_void, 4),
            E_INVALIDARG
        );
        assert_eq!(win64_xapu_disconnect(ptr::null_mut()), E_INVALIDARG);
        assert_eq!(win64_xapu_disconnect(bogus), E_INVALIDARG);

        // Disconnect and reject double-disconnect and post-disconnect calls.
        assert_eq!(win64_xapu_disconnect(handle), S_OK);
        assert_eq!(win64_xapu_disconnect(handle), E_INVALIDARG);
        assert_eq!(
            win64_xapu_enqueue_command(handle, ptr::null(), 0),
            E_INVALIDARG
        );
        assert_eq!(
            win64_xapu_get_result_count(handle, &mut count),
            E_INVALIDARG
        );
        assert_eq!(
            win64_xapu_dequeue_result(handle, ptr::null_mut(), 0),
            E_INVALIDARG
        );
    }
}

#[test]
fn xapu_connect_optional_result_ready_event() {
    let temp = TempDir::new("nyxia_xapu_event");
    let (kernel, _guard) = enter_temp_kernel(&temp);

    let input = XApuConnectInputParameters {
        size: size_of::<XApuConnectInputParameters>() as u32,
        options: XAPU_CONNECT_OPTION_ENABLE_RESULT_READY_EVENT,
    };

    unsafe {
        // Undersized output struct must not write `result_ready_event`.
        let mut small_output = XApuConnectOutputParameters {
            size: 8,
            _pad: 0,
            result_ready_event: 0xCAFE,
        };
        let mut h1: *mut c_void = ptr::null_mut();
        assert_eq!(win64_xapu_connect(&input, &mut small_output, &mut h1), S_OK);
        assert!(!h1.is_null());
        assert_eq!(small_output.result_ready_event, 0xCAFE);
        assert_eq!(win64_xapu_disconnect(h1), S_OK);

        // Full-sized output struct receives a real guest event handle.
        let mut full_output = XApuConnectOutputParameters {
            size: size_of::<XApuConnectOutputParameters>() as u32,
            _pad: 0,
            result_ready_event: 0,
        };
        let mut h2: *mut c_void = ptr::null_mut();
        assert_eq!(win64_xapu_connect(&input, &mut full_output, &mut h2), S_OK);
        assert!(!h2.is_null());
        assert_ne!(full_output.result_ready_event, 0);

        let ev = full_output.result_ready_event as u64;
        assert!(kernel.set_event(ev).is_ok());
        assert!(kernel.reset_event(ev).is_ok());

        // Disconnect closes the created event handle cleanly.
        assert_eq!(win64_xapu_disconnect(h2), S_OK);
        assert!(kernel.set_event(ev).is_err());
    }
}

#[test]
fn xapu_connect_with_zero_size_input_and_no_kernel_context() {
    let input = XApuConnectInputParameters {
        size: 0,
        options: XAPU_CONNECT_OPTION_ENABLE_RESULT_READY_EVENT,
    };
    let mut output = XApuConnectOutputParameters {
        size: size_of::<XApuConnectOutputParameters>() as u32,
        _pad: 0,
        result_ready_event: 0xBEEF,
    };
    let mut handle: *mut c_void = ptr::null_mut();

    unsafe {
        assert_eq!(win64_xapu_connect(&input, &mut output, &mut handle), S_OK);
        assert!(!handle.is_null());
        assert_eq!(output.result_ready_event, 0);
        assert_eq!(win64_xapu_disconnect(handle), S_OK);
    }
}
