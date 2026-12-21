use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use nyxia_os::GamepadState;

use crate::dstorage::E_NOTIMPL;
use crate::gdk::{E_INVALIDARG, S_OK};
use crate::kernel::KernelContext;

use super::gameinput::{
    GAMEINPUT_ASYNC_ENUMERATION, GAMEINPUT_BATTERY_NOT_PRESENT, GAMEINPUT_BLOCKING_ENUMERATION,
    GAMEINPUT_DEVICE_CONNECTED, GAMEINPUT_DEVICE_INPUT_ENABLED, GAMEINPUT_E_DEVICE_DISCONNECTED,
    GAMEINPUT_E_DEVICE_NOT_FOUND, GAMEINPUT_E_READING_NOT_FOUND, GAMEINPUT_E_REFERENCE_TOO_OLD,
    GAMEINPUT_FAMILY_VIRTUAL, GAMEINPUT_KIND_GAMEPAD, GAMEINPUT_KIND_KEYBOARD,
    GAMEINPUT_KIND_RACING_WHEEL, GAMEINPUT_NO_ENUMERATION, GameInputBatteryState,
    GameInputDeviceInfo, GameInputGamepadState, GameInputObject, IGameInputDeviceVtbl,
    IGameInputVtbl, win64_game_input_create,
};
use super::xmem::{
    XMEM_PAGE_SIZE_DEFAULT, XMEM_STATE, XMemMappingOp, xmem_apply_mapping_ops,
    xmem_remove_mappings_in_range,
};

nyxia_guest_fn! {
extern "win64" fn never_invoked_cb() {
        panic!("headless IGameInput callback registration must never invoke guest callbacks");
    }
}

unsafe fn create_gi() -> (*mut c_void, &'static IGameInputVtbl) {
    let mut gi_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(unsafe { win64_game_input_create(&mut gi_ptr) }, S_OK);
    assert!(!gi_ptr.is_null());
    let vtbl = unsafe { &**(gi_ptr as *const *const IGameInputVtbl) };
    (gi_ptr, vtbl)
}

#[derive(Default)]
struct CallbackCapture {
    called: AtomicUsize,
    token: AtomicU64,
    device: AtomicUsize,
    timestamp: AtomicU64,
    current_status: Mutex<u32>,
    previous_status: Mutex<u32>,
    token_ptr: AtomicUsize,
    observed_token_at_call: AtomicU64,
    had_kernel_ctx: AtomicBool,
    done_lock: Mutex<bool>,
    done_cv: Condvar,
}

nyxia_guest_fn! {
unsafe extern "win64" fn capture_device_cb(
    token: u64,
    ctx: *mut c_void,
    device: *mut c_void,
    timestamp: u64,
    current_status: u32,
    previous_status: u32,
) {
    let cap = unsafe { &*(ctx as *const CallbackCapture) };
    let tok_ptr = cap.token_ptr.load(Ordering::Acquire) as *const u64;
    if !tok_ptr.is_null() {
        cap.observed_token_at_call
            .store(unsafe { *tok_ptr }, Ordering::Release);
    }
    cap.token.store(token, Ordering::Release);
    cap.device.store(device as usize, Ordering::Release);
    cap.timestamp.store(timestamp, Ordering::Release);
    *cap.current_status.lock().unwrap_or_else(|e| e.into_inner()) = current_status;
    *cap.previous_status.lock().unwrap_or_else(|e| e.into_inner()) = previous_status;
    cap.had_kernel_ctx
        .store(KernelContext::current().is_some(), Ordering::Release);
    cap.called.fetch_add(1, Ordering::AcqRel);
    let mut done = cap.done_lock.lock().unwrap_or_else(|e| e.into_inner());
    *done = true;
    cap.done_cv.notify_all();
}
}

unsafe fn reading_vtable_fn<T: Copy>(reading: *mut c_void, slot: usize) -> T {
    let vtbl = unsafe { *(reading as *const *const usize) };
    unsafe { std::mem::transmute_copy(&*vtbl.add(slot)) }
}

unsafe fn reading_release(reading: *mut c_void) -> u32 {
    let release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32) =
        unsafe { reading_vtable_fn(reading, 2) };
    unsafe { release(reading) }
}

unsafe fn reading_get_kind(reading: *mut c_void) -> u32 {
    let f: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32) =
        unsafe { reading_vtable_fn(reading, 3) };
    unsafe { f(reading) }
}

unsafe fn reading_get_seq(reading: *mut c_void, kind: u32) -> u64 {
    let f: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32) -> u64) =
        unsafe { reading_vtable_fn(reading, 4) };
    unsafe { f(reading, kind) }
}

unsafe fn reading_get_device(reading: *mut c_void, out: *mut *mut c_void) {
    let f: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut *mut c_void)) =
        unsafe { reading_vtable_fn(reading, 6) };
    unsafe { f(reading, out) };
}

unsafe fn reading_get_gamepad_state(
    reading: *mut c_void,
    state: *mut GameInputGamepadState,
) -> bool {
    let f: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut GameInputGamepadState) -> bool
    ) = unsafe { reading_vtable_fn(reading, 22) };
    unsafe { f(reading, state) }
}

struct TestVfsDir(std::path::PathBuf);

impl Drop for TestVfsDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn make_test_kernel_ctx() -> (Arc<KernelContext>, TestVfsDir) {
    static NEXT_DIR: AtomicU64 = AtomicU64::new(0);
    let id = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
    let path =
        std::env::temp_dir().join(format!("nyxia-gameinput-test-{}-{id}", std::process::id()));
    let _ = std::fs::remove_dir_all(&path);
    std::fs::create_dir_all(&path).expect("create isolated temp dir");
    let dir = TestVfsDir(path);
    let vfs = Arc::new(nyxia_vfs::LooseDirVfs::open(&dir.0).expect("open isolated temp dir VFS"));
    let ctx = KernelContext::new(
        vfs,
        Arc::from(nyxia_os::default_memory()),
        Arc::from(nyxia_os::default_clock()),
    );
    (ctx, dir)
}

#[test]
fn game_input_constants_match_public_gdk() {
    assert_eq!(GAMEINPUT_E_DEVICE_DISCONNECTED, 0x838A_0001u32 as i32);
    assert_eq!(GAMEINPUT_E_DEVICE_NOT_FOUND, 0x838A_0002u32 as i32);
    assert_eq!(GAMEINPUT_E_READING_NOT_FOUND, 0x838A_0003u32 as i32);
    assert_eq!(GAMEINPUT_E_REFERENCE_TOO_OLD, 0x838A_0004u32 as i32);
    assert_eq!(GAMEINPUT_KIND_KEYBOARD, 0x0000_0010);
    assert_eq!(GAMEINPUT_KIND_GAMEPAD, 0x0004_0000);
    assert_eq!(GAMEINPUT_KIND_RACING_WHEEL, 0x0008_0000);
    assert_eq!(GAMEINPUT_DEVICE_CONNECTED, 0x0000_0001);
    assert_eq!(GAMEINPUT_DEVICE_INPUT_ENABLED, 0x0000_0002);
    assert_eq!(GAMEINPUT_NO_ENUMERATION, 0);
    assert_eq!(GAMEINPUT_ASYNC_ENUMERATION, 1);
    assert_eq!(GAMEINPUT_BLOCKING_ENUMERATION, 2);
}

#[test]
fn game_input_registers_all_four_callbacks_with_monotonic_nonzero_tokens() {
    let cb = never_invoked_cb as *const () as usize;
    unsafe {
        let (gi, vtbl) = create_gi();

        let mut t_reading = 0u64;
        let mut t_device = 0u64;
        let mut t_sysbtn = 0u64;
        let mut t_kbd = 0u64;

        assert_eq!(
            (vtbl.register_reading_callback)(
                gi,
                std::ptr::null_mut(),
                GAMEINPUT_KIND_GAMEPAD,
                0.0,
                std::ptr::null_mut(),
                cb,
                &mut t_reading,
            ),
            S_OK
        );
        assert_eq!(
            (vtbl.register_device_callback)(
                gi,
                std::ptr::null_mut(),
                GAMEINPUT_KIND_GAMEPAD,
                GAMEINPUT_DEVICE_CONNECTED,
                GAMEINPUT_NO_ENUMERATION,
                std::ptr::null_mut(),
                cb,
                &mut t_device,
            ),
            S_OK
        );
        assert_eq!(
            (vtbl.register_system_button_callback)(
                gi,
                std::ptr::null_mut(),
                1,
                std::ptr::null_mut(),
                cb,
                &mut t_sysbtn,
            ),
            S_OK
        );
        assert_eq!(
            (vtbl.register_keyboard_layout_callback)(
                gi,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                cb,
                &mut t_kbd,
            ),
            S_OK
        );

        assert!(t_reading > 0);
        assert!(t_device > t_reading);
        assert!(t_sysbtn > t_device);
        assert!(t_kbd > t_sysbtn);

        assert_eq!((vtbl.release)(gi), 0);
    }
}

#[test]
fn game_input_allows_null_callback_token_out_pointer() {
    let cb = never_invoked_cb as *const () as usize;
    unsafe {
        let (gi, vtbl) = create_gi();

        assert_eq!(
            (vtbl.register_reading_callback)(
                gi,
                std::ptr::null_mut(),
                0,
                0.0,
                std::ptr::null_mut(),
                cb,
                std::ptr::null_mut(),
            ),
            S_OK
        );
        assert_eq!(
            (vtbl.register_device_callback)(
                gi,
                std::ptr::null_mut(),
                0,
                0,
                GAMEINPUT_NO_ENUMERATION,
                std::ptr::null_mut(),
                cb,
                std::ptr::null_mut(),
            ),
            S_OK
        );
        assert_eq!(
            (vtbl.register_system_button_callback)(
                gi,
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                cb,
                std::ptr::null_mut(),
            ),
            S_OK
        );
        assert_eq!(
            (vtbl.register_keyboard_layout_callback)(
                gi,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                cb,
                std::ptr::null_mut(),
            ),
            S_OK
        );

        // Subsequent registration with an out-pointer must continue monotonically.
        let mut next_tok = 0u64;
        assert_eq!(
            (vtbl.register_reading_callback)(
                gi,
                std::ptr::null_mut(),
                0,
                0.0,
                std::ptr::null_mut(),
                cb,
                &mut next_tok,
            ),
            S_OK
        );
        assert_eq!(next_tok, 5);

        assert_eq!((vtbl.release)(gi), 0);
    }
}

#[test]
fn game_input_rejects_null_this_or_callback_and_zeroes_token() {
    let cb = never_invoked_cb as *const () as usize;
    let sentinel = 0x1234_5678u64;

    unsafe {
        let (gi, vtbl) = create_gi();

        for (this, func) in [
            (std::ptr::null_mut(), cb),
            (gi, 0),
            (std::ptr::null_mut(), 0),
        ] {
            let mut tok = sentinel;
            assert_eq!(
                (vtbl.register_reading_callback)(
                    this,
                    std::ptr::null_mut(),
                    0,
                    0.0,
                    std::ptr::null_mut(),
                    func,
                    &mut tok,
                ),
                E_INVALIDARG
            );
            assert_eq!(tok, 0);

            let mut tok = sentinel;
            assert_eq!(
                (vtbl.register_device_callback)(
                    this,
                    std::ptr::null_mut(),
                    0,
                    0,
                    GAMEINPUT_NO_ENUMERATION,
                    std::ptr::null_mut(),
                    func,
                    &mut tok,
                ),
                E_INVALIDARG
            );
            assert_eq!(tok, 0);

            let mut tok = sentinel;
            assert_eq!(
                (vtbl.register_system_button_callback)(
                    this,
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null_mut(),
                    func,
                    &mut tok,
                ),
                E_INVALIDARG
            );
            assert_eq!(tok, 0);

            let mut tok = sentinel;
            assert_eq!(
                (vtbl.register_keyboard_layout_callback)(
                    this,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    func,
                    &mut tok,
                ),
                E_INVALIDARG
            );
            assert_eq!(tok, 0);
        }

        // Null out-pointer with invalid args still returns E_INVALIDARG safely.
        assert_eq!(
            (vtbl.register_reading_callback)(
                gi,
                std::ptr::null_mut(),
                0,
                0.0,
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
            ),
            E_INVALIDARG
        );

        assert_eq!((vtbl.release)(gi), 0);
    }
}

#[test]
fn game_input_stop_and_single_shot_unregister_lifecycle() {
    let cb = never_invoked_cb as *const () as usize;
    unsafe {
        let (gi, vtbl) = create_gi();

        let mut tok1 = 0u64;
        let mut tok2 = 0u64;
        assert_eq!(
            (vtbl.register_reading_callback)(
                gi,
                std::ptr::null_mut(),
                0,
                0.0,
                std::ptr::null_mut(),
                cb,
                &mut tok1,
            ),
            S_OK
        );
        assert_eq!(
            (vtbl.register_device_callback)(
                gi,
                std::ptr::null_mut(),
                0,
                0,
                GAMEINPUT_NO_ENUMERATION,
                std::ptr::null_mut(),
                cb,
                &mut tok2,
            ),
            S_OK
        );

        // StopCallback is safe for null this, 0, unknown token, and registered tokens.
        (vtbl.stop_callback)(std::ptr::null_mut(), tok1);
        (vtbl.stop_callback)(gi, 0);
        (vtbl.stop_callback)(gi, 999);
        (vtbl.stop_callback)(gi, tok1);

        // UnregisterCallback rejects 0, null this, and unknown tokens.
        assert!(!(vtbl.unregister_callback)(gi, 0, 0));
        assert!(!(vtbl.unregister_callback)(std::ptr::null_mut(), tok1, 0));
        assert!(!(vtbl.unregister_callback)(gi, 999, 0));

        // Registered token unregisters exactly once.
        assert!((vtbl.unregister_callback)(gi, tok1, 0));
        assert!(!(vtbl.unregister_callback)(gi, tok1, 0));

        // Independent token remains registered until unregistered once.
        (vtbl.stop_callback)(gi, tok2);
        assert!((vtbl.unregister_callback)(gi, tok2, 0));
        assert!(!(vtbl.unregister_callback)(gi, tok2, 0));

        assert_eq!((vtbl.release)(gi), 0);
    }
}

#[test]
fn game_input_callback_token_skips_zero_and_active_tokens_on_wrap() {
    let obj = GameInputObject::new();
    // Reserve token 1 while active so wraparound past u64::MAX skips both 0 and 1.
    assert_eq!(obj.register_callback_token(), 1);
    obj.next_callback_token.store(u64::MAX, Ordering::Relaxed);

    assert_eq!(obj.register_callback_token(), u64::MAX);
    // Wraparound hits 0 (skipped) and 1 (already active, skipped), returning 2.
    assert_eq!(obj.register_callback_token(), 2);
    assert_eq!(obj.register_callback_token(), 3);
}

#[test]
fn game_input_device_abi_info_and_find_device_from_id() {
    assert_eq!(std::mem::size_of::<GameInputDeviceInfo>(), 0x140);
    assert_eq!(std::mem::offset_of!(GameInputDeviceInfo, device_id), 0x20);
    assert_eq!(
        std::mem::offset_of!(GameInputDeviceInfo, supported_input),
        0x68
    );
    assert_eq!(
        std::mem::offset_of!(GameInputDeviceInfo, display_name),
        0x128
    );
    assert_eq!(
        std::mem::size_of::<IGameInputDeviceVtbl>(),
        22 * std::mem::size_of::<usize>()
    );

    unsafe {
        let (gi, vtbl) = create_gi();

        let mut reading = std::ptr::null_mut();
        assert_eq!(
            (vtbl.get_current_reading)(
                gi,
                GAMEINPUT_KIND_GAMEPAD,
                std::ptr::null_mut(),
                &mut reading
            ),
            S_OK
        );
        assert!(!reading.is_null());

        let mut dev1 = std::ptr::null_mut();
        reading_get_device(reading, &mut dev1);
        assert!(!dev1.is_null());

        let d_vtbl = &**(dev1 as *const *const IGameInputDeviceVtbl);
        assert_eq!(
            (d_vtbl.get_device_status)(dev1),
            GAMEINPUT_DEVICE_CONNECTED | GAMEINPUT_DEVICE_INPUT_ENABLED
        );
        let info = (d_vtbl.get_device_info)(dev1);
        assert!(!info.is_null());

        // Raw byte-offset assertions against the public GDK v0 `GameInputDeviceInfo` layout.
        let raw = info as *const u8;
        assert_eq!((raw.add(0x00) as *const u32).read_unaligned(), 0x140);
        assert_eq!(
            (raw.add(0x60) as *const i32).read_unaligned(),
            GAMEINPUT_FAMILY_VIRTUAL
        );
        assert_eq!((raw.add(0x64) as *const u32).read_unaligned(), 0); // capabilities
        assert_eq!(
            (raw.add(0x68) as *const u32).read_unaligned(),
            GAMEINPUT_KIND_GAMEPAD
        );
        assert_eq!((raw.add(0x6C) as *const u32).read_unaligned(), 0); // supportedRumbleMotors
        assert_eq!((raw.add(0x128) as *const usize).read_unaligned(), 0); // displayName
        assert_eq!((raw.add(0x138) as *const usize).read_unaligned(), 0); // deviceDescriptorData

        // GetBatteryState initializes the full 20-byte struct.
        let mut battery = GameInputBatteryState {
            charge_rate: 1.0,
            max_charge_rate: 2.0,
            remaining_capacity: 3.0,
            full_charge_capacity: 4.0,
            status: -1,
        };
        (d_vtbl.get_battery_state)(dev1, &mut battery);
        assert_eq!(battery.status, GAMEINPUT_BATTERY_NOT_PRESENT);
        assert_eq!(battery.charge_rate, 0.0);
        assert_eq!(battery.remaining_capacity, 0.0);
        assert_eq!(battery.full_charge_capacity, 0.0);

        // Safe no-op / stub checks (including v0 slot 21 ReleaseExclusiveRawDeviceAccess).
        (d_vtbl.set_rumble_state)(dev1, std::ptr::null());
        assert!(!(d_vtbl.is_force_feedback_motor_powered_on)(dev1, 0));
        assert_eq!(
            (d_vtbl.set_haptic_motor_state)(dev1, 0, std::ptr::null()),
            E_NOTIMPL
        );
        let mut raw_out = 0x1usize as *mut c_void;
        assert_eq!(
            (d_vtbl.create_raw_device_report)(dev1, 0, 0, &mut raw_out),
            E_NOTIMPL
        );
        assert!(raw_out.is_null());
        assert!(!(d_vtbl.acquire_exclusive_raw_device_access)(dev1, 0));
        (d_vtbl.release_exclusive_raw_device_access)(dev1);

        // FindDeviceFromId resolves the exact same device pointer (AddRef'd).
        let mut dev2 = std::ptr::null_mut();
        assert_eq!(
            (vtbl.find_device_from_id)(gi, (*info).device_id.as_ptr(), &mut dev2),
            S_OK
        );
        assert_eq!(dev1, dev2);

        // Wrong ID returns GAMEINPUT_E_DEVICE_NOT_FOUND and nulls out pointer.
        let mut bad_id = (*info).device_id;
        bad_id[0] ^= 0xFF;
        let mut dev_missing = 0x1usize as *mut c_void;
        assert_eq!(
            (vtbl.find_device_from_id)(gi, bad_id.as_ptr(), &mut dev_missing),
            GAMEINPUT_E_DEVICE_NOT_FOUND
        );
        assert!(dev_missing.is_null());

        // Null ID also fails cleanly.
        assert_eq!(
            (vtbl.find_device_from_id)(gi, std::ptr::null(), &mut dev_missing),
            GAMEINPUT_E_DEVICE_NOT_FOUND
        );

        // Device remains valid even after IGameInput and reading are released.
        assert_eq!(reading_release(reading), 0);
        assert_eq!((vtbl.release)(gi), 0);
        assert_eq!((d_vtbl.get_device_status)(dev1), 0x3);
        assert_eq!((d_vtbl.release)(dev2), 1);
        assert_eq!((d_vtbl.release)(dev1), 0);
    }
}

#[test]
fn game_input_blocking_device_callback_invokes_inline_with_token_written_first() {
    let cap = Arc::new(CallbackCapture::default());
    let cb = capture_device_cb as *const () as usize;

    unsafe {
        let (gi, vtbl) = create_gi();
        let mut tok = 0u64;
        cap.token_ptr
            .store((&raw mut tok) as usize, Ordering::Release);

        assert_eq!(
            (vtbl.register_device_callback)(
                gi,
                std::ptr::null_mut(),
                GAMEINPUT_KIND_GAMEPAD,
                GAMEINPUT_DEVICE_CONNECTED,
                GAMEINPUT_BLOCKING_ENUMERATION,
                Arc::as_ptr(&cap) as *mut c_void,
                cb,
                &mut tok,
            ),
            S_OK
        );
        assert_ne!(tok, 0);
        assert_eq!(cap.called.load(Ordering::Acquire), 1);
        assert_eq!(cap.token.load(Ordering::Acquire), tok);
        assert_eq!(cap.observed_token_at_call.load(Ordering::Acquire), tok);
        assert_ne!(cap.device.load(Ordering::Acquire), 0);
        assert_eq!(
            *cap.current_status.lock().unwrap_or_else(|e| e.into_inner()),
            GAMEINPUT_DEVICE_CONNECTED | GAMEINPUT_DEVICE_INPUT_ENABLED
        );
        assert_eq!(
            *cap.previous_status
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
            0
        );

        // Non-matching kind/status filters do not invoke callback.
        let mut tok2 = 0u64;
        assert_eq!(
            (vtbl.register_device_callback)(
                gi,
                std::ptr::null_mut(),
                GAMEINPUT_KIND_KEYBOARD,
                GAMEINPUT_DEVICE_CONNECTED,
                GAMEINPUT_BLOCKING_ENUMERATION,
                Arc::as_ptr(&cap) as *mut c_void,
                cb,
                &mut tok2,
            ),
            S_OK
        );
        assert_eq!(cap.called.load(Ordering::Acquire), 1);

        assert!((vtbl.unregister_callback)(gi, tok, 0));
        assert!((vtbl.unregister_callback)(gi, tok2, 0));
        assert_eq!((vtbl.release)(gi), 0);
    }
}

#[test]
fn game_input_async_device_callback_propagates_kernel_ctx_and_unregisters_cleanly() {
    let (kctx, _vfs_dir) = make_test_kernel_ctx();
    let _guard = KernelContext::enter(&kctx);

    let cap = Arc::new(CallbackCapture::default());
    let cb = capture_device_cb as *const () as usize;

    unsafe {
        let (gi, vtbl) = create_gi();
        let mut tok = 0u64;
        cap.token_ptr
            .store((&raw mut tok) as usize, Ordering::Release);

        assert_eq!(
            (vtbl.register_device_callback)(
                gi,
                std::ptr::null_mut(),
                GAMEINPUT_KIND_GAMEPAD,
                GAMEINPUT_DEVICE_CONNECTED,
                GAMEINPUT_ASYNC_ENUMERATION,
                Arc::as_ptr(&cap) as *mut c_void,
                cb,
                &mut tok,
            ),
            S_OK
        );
        assert_ne!(tok, 0);

        let done = cap.done_lock.lock().unwrap_or_else(|e| e.into_inner());
        let (done, _) = cap
            .done_cv
            .wait_timeout_while(done, Duration::from_secs(5), |d| !*d)
            .unwrap_or_else(|e| e.into_inner());
        assert!(*done, "async device callback did not complete in time");
        drop(done);

        assert_eq!(cap.called.load(Ordering::Acquire), 1);
        assert_eq!(cap.token.load(Ordering::Acquire), tok);
        assert_eq!(cap.observed_token_at_call.load(Ordering::Acquire), tok);
        assert!(cap.had_kernel_ctx.load(Ordering::Acquire));
        assert_ne!(cap.device.load(Ordering::Acquire), 0);

        (vtbl.stop_callback)(gi, tok);
        assert!((vtbl.unregister_callback)(gi, tok, 1_000_000));
        assert!(!(vtbl.unregister_callback)(gi, tok, 0));
        assert_eq!((vtbl.release)(gi), 0);
    }
}

#[test]
fn game_input_reading_history_progression_clamping_and_eviction() {
    let (kctx, _vfs_dir) = make_test_kernel_ctx();
    let _guard = KernelContext::enter(&kctx);

    kctx.input()
        .set_gamepad_state(
            0,
            GamepadState {
                connected: true,
                packet_number: 0,
                buttons: 0x1000, // A
                left_trigger: 255,
                right_trigger: 0,
                thumb_lx: i16::MIN,
                thumb_ly: i16::MAX,
                thumb_rx: 0,
                thumb_ry: i16::MIN,
            },
        )
        .expect("set state 1");

    unsafe {
        let (gi, vtbl) = create_gi();

        // Unknown input_kind fails with GAMEINPUT_E_READING_NOT_FOUND.
        let mut r_bad = std::ptr::null_mut();
        assert_eq!(
            (vtbl.get_current_reading)(
                gi,
                GAMEINPUT_KIND_KEYBOARD,
                std::ptr::null_mut(),
                &mut r_bad
            ),
            GAMEINPUT_E_READING_NOT_FOUND
        );
        assert!(r_bad.is_null());

        // Unknown device pointer fails with GAMEINPUT_E_DEVICE_NOT_FOUND.
        let fake_dev = 0xDEAD_BEEFusize as *mut c_void;
        assert_eq!(
            (vtbl.get_current_reading)(gi, GAMEINPUT_KIND_GAMEPAD, fake_dev, &mut r_bad),
            GAMEINPUT_E_DEVICE_NOT_FOUND
        );

        let mut r1 = std::ptr::null_mut();
        assert_eq!(
            (vtbl.get_current_reading)(gi, GAMEINPUT_KIND_GAMEPAD, std::ptr::null_mut(), &mut r1),
            S_OK
        );
        assert_eq!(reading_get_kind(r1), GAMEINPUT_KIND_GAMEPAD);
        let seq1 = reading_get_seq(r1, GAMEINPUT_KIND_GAMEPAD);
        assert_eq!(seq1, 1);
        assert_eq!(reading_get_seq(r1, GAMEINPUT_KIND_KEYBOARD), 0);

        let mut gp1 = GameInputGamepadState::default();
        assert!(reading_get_gamepad_state(r1, &mut gp1));
        assert_eq!(gp1.buttons, 0x0000_0004);
        assert_eq!(gp1.left_thumbstick_x, -1.0);
        assert_eq!(gp1.left_thumbstick_y, 1.0);
        assert_eq!(gp1.right_thumbstick_y, -1.0);

        // Re-setting identical payload via `set_gamepad_state` bumps `packet_number` only
        // and must NOT advance the GameInput sequence number or append a duplicate entry.
        kctx.input()
            .set_gamepad_state(
                0,
                GamepadState {
                    connected: true,
                    packet_number: 99,
                    buttons: 0x1000, // A
                    left_trigger: 255,
                    right_trigger: 0,
                    thumb_lx: i16::MIN,
                    thumb_ly: i16::MAX,
                    thumb_rx: 0,
                    thumb_ry: i16::MIN,
                },
            )
            .expect("re-set identical state");
        let mut r1_dup = std::ptr::null_mut();
        assert_eq!(
            (vtbl.get_current_reading)(
                gi,
                GAMEINPUT_KIND_GAMEPAD,
                std::ptr::null_mut(),
                &mut r1_dup
            ),
            S_OK
        );
        assert_eq!(reading_get_seq(r1_dup, GAMEINPUT_KIND_GAMEPAD), seq1);
        assert_eq!(reading_release(r1_dup), 0);

        // No newer or older reading yet.
        let mut r_none = std::ptr::null_mut();
        assert_eq!(
            (vtbl.get_next_reading)(
                gi,
                r1,
                GAMEINPUT_KIND_GAMEPAD,
                std::ptr::null_mut(),
                &mut r_none
            ),
            GAMEINPUT_E_READING_NOT_FOUND
        );
        assert_eq!(
            (vtbl.get_previous_reading)(
                gi,
                r1,
                GAMEINPUT_KIND_GAMEPAD,
                std::ptr::null_mut(),
                &mut r_none
            ),
            GAMEINPUT_E_READING_NOT_FOUND
        );

        // Update state -> GetNextReading samples it automatically and increments sequence.
        kctx.input()
            .set_gamepad_state(
                0,
                GamepadState {
                    connected: true,
                    packet_number: 0,
                    buttons: 0x2000, // B
                    left_trigger: 0,
                    right_trigger: 128,
                    thumb_lx: 0,
                    thumb_ly: 0,
                    thumb_rx: 16384,
                    thumb_ry: 0,
                },
            )
            .expect("set state 2");

        let mut r2 = std::ptr::null_mut();
        assert_eq!(
            (vtbl.get_next_reading)(
                gi,
                r1,
                GAMEINPUT_KIND_GAMEPAD,
                std::ptr::null_mut(),
                &mut r2
            ),
            S_OK
        );
        let seq2 = reading_get_seq(r2, GAMEINPUT_KIND_GAMEPAD);
        assert_eq!(seq2, 2);
        let mut gp2 = GameInputGamepadState::default();
        assert!(reading_get_gamepad_state(r2, &mut gp2));
        assert_eq!(gp2.buttons, 0x0000_0008);

        // GetPreviousReading walks back to r1.
        let mut r1_back = std::ptr::null_mut();
        assert_eq!(
            (vtbl.get_previous_reading)(
                gi,
                r2,
                GAMEINPUT_KIND_GAMEPAD,
                std::ptr::null_mut(),
                &mut r1_back
            ),
            S_OK
        );
        assert_eq!(reading_get_seq(r1_back, GAMEINPUT_KIND_GAMEPAD), seq1);
        assert_eq!(reading_release(r1_back), 0);

        // Push >128 distinct updates so r1 is evicted from the bounded ring buffer.
        for i in 0..135u32 {
            kctx.input()
                .set_gamepad_state(
                    0,
                    GamepadState {
                        connected: true,
                        packet_number: 0,
                        buttons: 0x1000,
                        left_trigger: (i & 0xFF) as u8,
                        right_trigger: ((i >> 1) & 0xFF) as u8,
                        thumb_lx: i as i16,
                        thumb_ly: 0,
                        thumb_rx: 0,
                        thumb_ry: 0,
                    },
                )
                .expect("set eviction state");
            let mut tmp = std::ptr::null_mut();
            assert_eq!(
                (vtbl.get_current_reading)(
                    gi,
                    GAMEINPUT_KIND_GAMEPAD,
                    std::ptr::null_mut(),
                    &mut tmp
                ),
                S_OK
            );
            assert_eq!(reading_release(tmp), 0);
        }

        let mut r_evicted = std::ptr::null_mut();
        assert_eq!(
            (vtbl.get_next_reading)(
                gi,
                r1,
                GAMEINPUT_KIND_GAMEPAD,
                std::ptr::null_mut(),
                &mut r_evicted
            ),
            GAMEINPUT_E_REFERENCE_TOO_OLD
        );
        assert_eq!(
            (vtbl.get_previous_reading)(
                gi,
                r1,
                GAMEINPUT_KIND_GAMEPAD,
                std::ptr::null_mut(),
                &mut r_evicted
            ),
            GAMEINPUT_E_REFERENCE_TOO_OLD
        );

        assert_eq!(reading_release(r2), 0);
        assert_eq!(reading_release(r1), 0);
        assert_eq!((vtbl.release)(gi), 0);
    }
}

#[test]
fn xmem_remove_mappings_in_range_handles_all_overlap_shapes() {
    // Disjoint: removing outside existing intervals leaves them untouched.
    let mut m = BTreeMap::from([(0x1000, 0x1000), (0x4000, 0x2000)]);
    xmem_remove_mappings_in_range(&mut m, 0x2000, 0x4000);
    assert_eq!(m, BTreeMap::from([(0x1000, 0x1000), (0x4000, 0x2000)]));

    // Empty/inverted ranges are no-ops.
    xmem_remove_mappings_in_range(&mut m, 0x1000, 0x1000);
    xmem_remove_mappings_in_range(&mut m, 0x5000, 0x4000);
    assert_eq!(m, BTreeMap::from([(0x1000, 0x1000), (0x4000, 0x2000)]));

    // Full overlap removes the exact interval.
    let mut m = BTreeMap::from([(0x1000, 0x1000), (0x3000, 0x1000)]);
    xmem_remove_mappings_in_range(&mut m, 0x1000, 0x2000);
    assert_eq!(m, BTreeMap::from([(0x3000, 0x1000)]));

    // Partial left overlap trims the prefix of an interval starting at `start..end`.
    let mut m = BTreeMap::from([(0x2000, 0x3000)]);
    xmem_remove_mappings_in_range(&mut m, 0x1000, 0x3000);
    assert_eq!(m, BTreeMap::from([(0x3000, 0x2000)]));

    // Partial left overlap starting exactly at `base`.
    let mut m = BTreeMap::from([(0x2000, 0x3000)]);
    xmem_remove_mappings_in_range(&mut m, 0x2000, 0x3000);
    assert_eq!(m, BTreeMap::from([(0x3000, 0x2000)]));

    // Partial right overlap trims the tail of a predecessor interval.
    let mut m = BTreeMap::from([(0x2000, 0x3000)]);
    xmem_remove_mappings_in_range(&mut m, 0x4000, 0x6000);
    assert_eq!(m, BTreeMap::from([(0x2000, 0x2000)]));

    // Interior split: predecessor strictly containing `[start, end)` splits into two.
    let mut m = BTreeMap::from([(0x1000, 0x5000)]);
    xmem_remove_mappings_in_range(&mut m, 0x2000, 0x4000);
    assert_eq!(m, BTreeMap::from([(0x1000, 0x1000), (0x4000, 0x2000)]));

    // Multi-interval span: trims predecessor tail, drops middle intervals, trims final head.
    let mut m = BTreeMap::from([
        (0x0000, 0x1000),
        (0x1000, 0x3000),
        (0x5000, 0x1000),
        (0x7000, 0x1000),
        (0x9000, 0x4000),
        (0xE000, 0x1000),
    ]);
    xmem_remove_mappings_in_range(&mut m, 0x2000, 0xB000);
    assert_eq!(
        m,
        BTreeMap::from([
            (0x0000, 0x1000),
            (0x1000, 0x1000),
            (0xB000, 0x2000),
            (0xE000, 0x1000),
        ])
    );

    // Saturating end bound at usize::MAX leaves no zero-length suffix.
    let max_base = usize::MAX - 0x1FFF;
    let mut m = BTreeMap::from([(max_base, 0x1FFF)]);
    xmem_remove_mappings_in_range(&mut m, max_base + 0x1000, usize::MAX);
    assert_eq!(m, BTreeMap::from([(max_base, 0x1000)]));
}

#[test]
fn xmem_mapping_ops_scale_linear_log_for_many_single_pages() {
    const PAGE_COUNT: usize = 24_000;
    const BASE_VA: usize = 0x4000_0000_0000;

    let baseline = {
        let guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
        guard.mappings.len()
    };

    let start = Instant::now();
    for i in 0..PAGE_COUNT {
        let va = BASE_VA + i * XMEM_PAGE_SIZE_DEFAULT;
        xmem_apply_mapping_ops(&[XMemMappingOp::Map {
            start: va,
            len: XMEM_PAGE_SIZE_DEFAULT,
        }]);
    }
    let after_map = {
        let guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
        guard.mappings.len()
    };
    assert_eq!(after_map, baseline + PAGE_COUNT);

    for i in 0..PAGE_COUNT {
        let va = BASE_VA + i * XMEM_PAGE_SIZE_DEFAULT;
        xmem_apply_mapping_ops(&[XMemMappingOp::Unmap {
            start: va,
            end: va + XMEM_PAGE_SIZE_DEFAULT,
        }]);
    }
    let elapsed = start.elapsed();

    let after_unmap = {
        let guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
        guard.mappings.len()
    };
    assert_eq!(after_unmap, baseline);
    assert!(
        elapsed.as_secs() < 10,
        "mapping and unmapping {PAGE_COUNT} pages took {elapsed:?} (expected O(N log N))"
    );
}
