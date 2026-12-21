use std::collections::{BTreeMap, HashSet};
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64};
use std::time::Instant;

use crate::gdk::{E_INVALIDARG, S_OK};

use super::gameinput::{GameInputObject, IGameInputVtbl, game_input_vtbl, win64_game_input_create};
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
                0x0008_0000,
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
                0x0008_0000,
                1,
                0,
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
                0,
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
                0,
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
    let obj = GameInputObject {
        lp_vtbl: game_input_vtbl(),
        refcount: AtomicU32::new(1),
        focus_policy: AtomicU32::new(0),
        next_callback_token: AtomicU64::new(u64::MAX),
        registered_tokens: Mutex::new(HashSet::from([1])),
    };

    assert_eq!(obj.register_callback_token(), u64::MAX);
    // Wraparound hits 0 (skipped) and 1 (already active, skipped), returning 2.
    assert_eq!(obj.register_callback_token(), 2);
    assert_eq!(obj.register_callback_token(), 3);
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
