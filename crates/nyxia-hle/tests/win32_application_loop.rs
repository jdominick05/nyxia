//! Integration test for the Microsoft `Win32Application` window & message loop
//! lifecycle on `nyxia-hle`.

use nyxia_hle::nyxia_guest_fn;
use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use nyxia_hle::exports::ExportRegistry;
use nyxia_hle::kernel::abi::{
    win64_command_line_to_argv_w, win64_get_tick_count64, win64_local_free,
};
use nyxia_hle::kernel::{KernelContext, register_kernel_exports};
use nyxia_hle::pe::ImportSymbol;
use nyxia_hle::user32::{
    CREATESTRUCTA, CREATESTRUCTW, GWLP_USERDATA, MSG, PM_REMOVE, WM_CREATE, WM_PAINT, WM_QUIT,
    WNDCLASSEXA, WNDCLASSEXW, WS_OVERLAPPEDWINDOW, win64_create_window_ex_a,
    win64_create_window_ex_w, win64_def_window_proc_w, win64_destroy_window,
    win64_dispatch_message_w, win64_get_window_long_ptr_w, win64_invalidate_rect,
    win64_peek_message_w, win64_post_quit_message, win64_register_class_ex_a,
    win64_register_class_ex_w, win64_set_window_long_ptr_w, win64_set_window_text_w,
    win64_show_window, win64_translate_message, win64_validate_rect,
};
use nyxia_os::{default_clock, default_memory};
use nyxia_vfs::LooseDirVfs;

struct SampleState {
    magic: u64,
    paint_count: AtomicUsize,
}

nyxia_guest_fn! {
unsafe extern "win64" fn sample_wnd_proc(
    hwnd: isize,
    msg: u32,
    wparam: usize,
    lparam: isize,
) -> isize {
    match msg {
        WM_CREATE => {
            // SAFETY: `CreateWindowExW` passes a valid `CREATESTRUCTW` pointer as `lParam`.
            let cs = unsafe { &*(lparam as *const CREATESTRUCTW) };
            win64_set_window_long_ptr_w(hwnd, GWLP_USERDATA, cs.lp_create_params as isize);
            0
        }
        WM_PAINT => {
            let ptr = win64_get_window_long_ptr_w(hwnd, GWLP_USERDATA) as *const SampleState;
            assert!(!ptr.is_null());
            // SAFETY: `ptr` points to our live `SampleState`.
            let state = unsafe { &*ptr };
            assert_eq!(state.magic, 0xCAFE_BABE_4C00_1234);
            let count = state.paint_count.fetch_add(1, Ordering::Relaxed) + 1;
            if count >= 2 {
                win64_validate_rect(hwnd, std::ptr::null());
            }
            0
        }
        _ => win64_def_window_proc_w(hwnd, msg, wparam, lparam),
    }
}
}

fn utf16z(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

#[test]
fn win32_application_lifecycle_and_shell32_argv() {
    let dir = std::env::temp_dir().join(format!("nyxia-win32-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let vfs = Arc::new(LooseDirVfs::open(&dir).unwrap());
    let ctx = KernelContext::new(vfs, default_memory().into(), default_clock().into());
    let _scope = KernelContext::enter(&ctx);

    let mut reg = ExportRegistry::new();
    register_kernel_exports(&mut reg);
    let has = |dll: &str, name: &str| {
        reg.resolve(
            dll,
            &ImportSymbol::Name {
                hint: 0,
                name: name.into(),
            },
        )
        .is_some()
    };
    assert!(has("user32", "SetWindowLongPtrW"));
    assert!(has("user32", "GetWindowLongPtrW"));
    assert!(has("user32", "SetWindowLongPtrA"));
    assert!(has("user32", "GetWindowLongPtrA"));
    assert!(has("user32", "SetWindowTextW"));
    assert!(has("user32", "ValidateRect"));
    assert!(has("user32", "InvalidateRect"));
    assert!(has("kernel32", "GetTickCount64"));
    assert!(has("kernel32", "LocalFree"));
    assert!(has("shell32", "CommandLineToArgvW"));

    // Test CommandLineToArgvW + LocalFree + GetTickCount64
    let cmd = utf16z(r#"hello_triangle.exe --width "1280" --validation"#);
    let mut argc: i32 = 0;
    let argv = unsafe { win64_command_line_to_argv_w(cmd.as_ptr(), &mut argc) };
    assert!(!argv.is_null());
    assert_eq!(argc, 4);
    assert_eq!(win64_local_free(argv as usize), 0);
    assert_eq!(win64_local_free(0), 0);
    let _t0 = win64_get_tick_count64();

    // Test Win32Application window & message loop
    let class_name = utf16z("DXSampleClass");
    let title = utf16z("D3D12 Hello Triangle");
    let wcx = WNDCLASSEXW {
        cb_size: std::mem::size_of::<WNDCLASSEXW>() as u32,
        style: 0x0003,
        lpfn_wnd_proc: sample_wnd_proc as *const () as usize,
        cb_cls_extra: 0,
        cb_wnd_extra: 0,
        h_instance: 0x14000_0000,
        h_icon: 0,
        h_cursor: 0,
        hbr_background: 0,
        lpsz_menu_name: std::ptr::null(),
        lpsz_class_name: class_name.as_ptr(),
        h_icon_sm: 0,
    };
    let atom = unsafe { win64_register_class_ex_w(&wcx) };
    assert_ne!(atom, 0);

    let state = Box::new(SampleState {
        magic: 0xCAFE_BABE_4C00_1234,
        paint_count: AtomicUsize::new(0),
    });
    let state_ptr = (&*state as *const SampleState) as *mut c_void;

    let hwnd = unsafe {
        win64_create_window_ex_w(
            0,
            class_name.as_ptr(),
            title.as_ptr(),
            WS_OVERLAPPEDWINDOW,
            0,
            0,
            1280,
            720,
            0,
            0,
            0x14000_0000,
            state_ptr,
        )
    };
    assert_ne!(hwnd, 0);
    assert_eq!(
        win64_get_window_long_ptr_w(hwnd, GWLP_USERDATA),
        state_ptr as isize
    );

    let new_title = utf16z("D3D12 Hello Triangle: 60 fps");
    assert_eq!(
        unsafe { win64_set_window_text_w(hwnd, new_title.as_ptr()) },
        1
    );

    win64_show_window(hwnd, 1);

    let mut msg = MSG::default();
    // 1st PeekMessageW: delivers WM_PAINT (handler doesn't call ValidateRect on count==1)
    assert_eq!(
        unsafe { win64_peek_message_w(&mut msg, 0, 0, 0, PM_REMOVE) },
        1
    );
    assert_eq!(msg.message, WM_PAINT);
    win64_translate_message(&msg);
    unsafe { win64_dispatch_message_w(&msg) };
    assert_eq!(state.paint_count.load(Ordering::Relaxed), 1);

    // 2nd PeekMessageW: delivers WM_PAINT again because ValidateRect wasn't called yet;
    // handler calls ValidateRect on count==2.
    assert_eq!(
        unsafe { win64_peek_message_w(&mut msg, 0, 0, 0, PM_REMOVE) },
        1
    );
    assert_eq!(msg.message, WM_PAINT);
    unsafe { win64_dispatch_message_w(&msg) };
    assert_eq!(state.paint_count.load(Ordering::Relaxed), 2);

    // 3rd PeekMessageW: ValidateRect cleared needs_paint, so queue is idle (returns 0).
    assert_eq!(
        unsafe { win64_peek_message_w(&mut msg, 0, 0, 0, PM_REMOVE) },
        0
    );

    // InvalidateRect re-arms WM_PAINT.
    assert_eq!(win64_invalidate_rect(hwnd, std::ptr::null(), 0), 1);
    assert_eq!(
        unsafe { win64_peek_message_w(&mut msg, 0, 0, 0, PM_REMOVE) },
        1
    );
    assert_eq!(msg.message, WM_PAINT);
    assert_eq!(win64_validate_rect(hwnd, std::ptr::null()), 1);

    // PostQuitMessage(0) delivers WM_QUIT cleanly.
    win64_post_quit_message(0);
    assert_eq!(
        unsafe { win64_peek_message_w(&mut msg, 0, 0, 0, PM_REMOVE) },
        1
    );
    assert_eq!(msg.message, WM_QUIT);
    assert_eq!(win64_destroy_window(hwnd), 1);
}

nyxia_guest_fn! {
unsafe extern "win64" fn def_paint_wnd_proc(
    hwnd: isize,
    msg: u32,
    wparam: usize,
    lparam: isize,
) -> isize {
    match msg {
        WM_CREATE => {
            // SAFETY: `CreateWindowExW` passes a valid `CREATESTRUCTW` pointer as `lParam`.
            let cs = unsafe { &*(lparam as *const CREATESTRUCTW) };
            win64_set_window_long_ptr_w(hwnd, GWLP_USERDATA, cs.lp_create_params as isize);
            0
        }
        WM_PAINT => {
            let ptr = win64_get_window_long_ptr_w(hwnd, GWLP_USERDATA) as *const AtomicUsize;
            assert!(!ptr.is_null());
            // SAFETY: `ptr` points to our live `AtomicUsize`.
            unsafe { (*ptr).fetch_add(1, Ordering::Relaxed) };
            win64_def_window_proc_w(hwnd, msg, wparam, lparam)
        }
        _ => win64_def_window_proc_w(hwnd, msg, wparam, lparam),
    }
}
}

#[test]
fn def_window_proc_validates_wm_paint_and_exits_loop() {
    let dir = std::env::temp_dir().join(format!(
        "nyxia-win32-defwndproc-paint-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let vfs = Arc::new(LooseDirVfs::open(&dir).unwrap());
    let ctx = KernelContext::new(vfs, default_memory().into(), default_clock().into());
    let _scope = KernelContext::enter(&ctx);

    let class_name = utf16z("DefPaintClass");
    let title = utf16z("DefPaintWindow");
    let wcx = WNDCLASSEXW {
        cb_size: std::mem::size_of::<WNDCLASSEXW>() as u32,
        style: 0,
        lpfn_wnd_proc: def_paint_wnd_proc as *const () as usize,
        cb_cls_extra: 0,
        cb_wnd_extra: 0,
        h_instance: 0x14000_0000,
        h_icon: 0,
        h_cursor: 0,
        hbr_background: 0,
        lpsz_menu_name: std::ptr::null(),
        lpsz_class_name: class_name.as_ptr(),
        h_icon_sm: 0,
    };
    assert_ne!(unsafe { win64_register_class_ex_w(&wcx) }, 0);

    let paint_count = Box::new(AtomicUsize::new(0));
    let count_ptr = (&*paint_count as *const AtomicUsize) as *mut c_void;
    let hwnd = unsafe {
        win64_create_window_ex_w(
            0,
            class_name.as_ptr(),
            title.as_ptr(),
            WS_OVERLAPPEDWINDOW,
            0,
            0,
            640,
            480,
            0,
            0,
            0x14000_0000,
            count_ptr,
        )
    };
    assert_ne!(hwnd, 0);
    win64_show_window(hwnd, 1);

    // Null hwnd must not clear other windows' pending paint state.
    assert_eq!(win64_def_window_proc_w(0, WM_PAINT, 0, 0), 0);

    let mut msg = MSG::default();
    let mut iterations = 0;
    while unsafe { win64_peek_message_w(&mut msg, 0, 0, 0, PM_REMOVE) } != 0 {
        iterations += 1;
        assert_eq!(msg.message, WM_PAINT);
        assert!(iterations <= 4, "WM_PAINT pump did not terminate");
        win64_translate_message(&msg);
        unsafe { win64_dispatch_message_w(&msg) };
    }
    assert_eq!(iterations, 1);
    assert_eq!(paint_count.load(Ordering::Relaxed), 1);
    assert_eq!(
        unsafe { win64_peek_message_w(&mut msg, 0, 0, 0, PM_REMOVE) },
        0
    );

    // InvalidateRect re-arms WM_PAINT and DefWindowProc validates it once more.
    assert_eq!(win64_invalidate_rect(hwnd, std::ptr::null(), 0), 1);
    let mut rearm_iterations = 0;
    while unsafe { win64_peek_message_w(&mut msg, 0, 0, 0, PM_REMOVE) } != 0 {
        rearm_iterations += 1;
        assert_eq!(msg.message, WM_PAINT);
        assert!(
            rearm_iterations <= 4,
            "re-armed WM_PAINT pump did not terminate"
        );
        win64_translate_message(&msg);
        unsafe { win64_dispatch_message_w(&msg) };
    }
    assert_eq!(rearm_iterations, 1);
    assert_eq!(paint_count.load(Ordering::Relaxed), 2);
    assert_eq!(
        unsafe { win64_peek_message_w(&mut msg, 0, 0, 0, PM_REMOVE) },
        0
    );
    assert_eq!(win64_destroy_window(hwnd), 1);
}

#[test]
fn dispatch_message_without_wndproc_validates_wm_paint() {
    let dir = std::env::temp_dir().join(format!(
        "nyxia-win32-no-wndproc-paint-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let vfs = Arc::new(LooseDirVfs::open(&dir).unwrap());
    let ctx = KernelContext::new(vfs, default_memory().into(), default_clock().into());
    let _scope = KernelContext::enter(&ctx);

    let class_name = utf16z("NoWndProcClass");
    let title = utf16z("NoWndProcWindow");
    let wcx = WNDCLASSEXW {
        cb_size: std::mem::size_of::<WNDCLASSEXW>() as u32,
        style: 0,
        lpfn_wnd_proc: 0,
        cb_cls_extra: 0,
        cb_wnd_extra: 0,
        h_instance: 0x14000_0000,
        h_icon: 0,
        h_cursor: 0,
        hbr_background: 0,
        lpsz_menu_name: std::ptr::null(),
        lpsz_class_name: class_name.as_ptr(),
        h_icon_sm: 0,
    };
    assert_ne!(unsafe { win64_register_class_ex_w(&wcx) }, 0);

    let hwnd = unsafe {
        win64_create_window_ex_w(
            0,
            class_name.as_ptr(),
            title.as_ptr(),
            WS_OVERLAPPEDWINDOW,
            0,
            0,
            640,
            480,
            0,
            0,
            0x14000_0000,
            std::ptr::null_mut(),
        )
    };
    assert_ne!(hwnd, 0);
    win64_show_window(hwnd, 1);

    // Null hwnd must not clear other windows' pending paint state.
    let null_paint = MSG {
        hwnd: 0,
        message: WM_PAINT,
        ..MSG::default()
    };
    assert_eq!(unsafe { win64_dispatch_message_w(&null_paint) }, 0);

    let mut msg = MSG::default();
    let mut iterations = 0;
    while unsafe { win64_peek_message_w(&mut msg, 0, 0, 0, PM_REMOVE) } != 0 {
        iterations += 1;
        assert_eq!(msg.message, WM_PAINT);
        assert!(
            iterations <= 4,
            "no-wndproc WM_PAINT pump did not terminate"
        );
        win64_translate_message(&msg);
        assert_eq!(unsafe { win64_dispatch_message_w(&msg) }, 0);
    }
    assert_eq!(iterations, 1);
    assert_eq!(
        unsafe { win64_peek_message_w(&mut msg, 0, 0, 0, PM_REMOVE) },
        0
    );

    assert_eq!(win64_invalidate_rect(hwnd, std::ptr::null(), 0), 1);
    let mut rearm_iterations = 0;
    while unsafe { win64_peek_message_w(&mut msg, 0, 0, 0, PM_REMOVE) } != 0 {
        rearm_iterations += 1;
        assert_eq!(msg.message, WM_PAINT);
        assert!(
            rearm_iterations <= 4,
            "re-armed no-wndproc WM_PAINT pump did not terminate"
        );
        win64_translate_message(&msg);
        assert_eq!(unsafe { win64_dispatch_message_w(&msg) }, 0);
    }
    assert_eq!(rearm_iterations, 1);
    assert_eq!(
        unsafe { win64_peek_message_w(&mut msg, 0, 0, 0, PM_REMOVE) },
        0
    );
    assert_eq!(win64_destroy_window(hwnd), 1);
}

struct AnsiCreateCapture {
    lp_create_params: AtomicUsize,
    lpsz_name: AtomicUsize,
    lpsz_class: AtomicUsize,
    cx: std::sync::atomic::AtomicI32,
    cy: std::sync::atomic::AtomicI32,
    dw_ex_style: std::sync::atomic::AtomicU32,
}

nyxia_guest_fn! {
unsafe extern "win64" fn ansi_capture_wnd_proc(
    hwnd: isize,
    msg: u32,
    wparam: usize,
    lparam: isize,
) -> isize {
    if msg == WM_CREATE {
        // SAFETY: `CreateWindowExA` passes a valid `CREATESTRUCTA` pointer as `lParam`.
        let cs = unsafe { &*(lparam as *const CREATESTRUCTA) };
        win64_set_window_long_ptr_w(hwnd, GWLP_USERDATA, cs.lp_create_params as isize);
        if !cs.lp_create_params.is_null() {
            // SAFETY: Test passes a live `AnsiCreateCapture` pointer as `lp_param`.
            let cap = unsafe { &*(cs.lp_create_params as *const AnsiCreateCapture) };
            cap.lp_create_params
                .store(cs.lp_create_params as usize, Ordering::SeqCst);
            cap.lpsz_name.store(cs.lpsz_name as usize, Ordering::SeqCst);
            cap.lpsz_class
                .store(cs.lpsz_class as usize, Ordering::SeqCst);
            cap.cx.store(cs.cx, Ordering::SeqCst);
            cap.cy.store(cs.cy, Ordering::SeqCst);
            cap.dw_ex_style.store(cs.dw_ex_style, Ordering::SeqCst);
        }
        return 0;
    }
    win64_def_window_proc_w(hwnd, msg, wparam, lparam)
}
}

#[test]
fn create_window_ex_a_passes_createstructa_and_caps_ansi_strings() {
    let dir = std::env::temp_dir().join(format!("nyxia-win32-ansi-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let vfs = Arc::new(LooseDirVfs::open(&dir).unwrap());
    let ctx = KernelContext::new(vfs, default_memory().into(), default_clock().into());
    let _scope = KernelContext::enter(&ctx);

    // 1. Overlong (> 4096 bytes) ANSI class name and title are capped at 4096 bytes cleanly.
    //    Two distinct suffixes past byte 4096 still match the same capped class name.
    let mut reg_class = vec![b'C'; 4096];
    reg_class.extend_from_slice(b"_REG_TAIL\0");
    let mut lookup_class = vec![b'C'; 4096];
    lookup_class.extend_from_slice(b"_OTHER_TAIL\0");
    let mut long_title = vec![b'T'; 5000];
    long_title.push(0);

    let wcx = WNDCLASSEXA {
        cb_size: std::mem::size_of::<WNDCLASSEXA>() as u32,
        style: 0,
        lpfn_wnd_proc: ansi_capture_wnd_proc as *const () as usize,
        cb_cls_extra: 0,
        cb_wnd_extra: 0,
        h_instance: 0x14000_0000,
        h_icon: 0,
        h_cursor: 0,
        hbr_background: 0,
        lpsz_menu_name: std::ptr::null(),
        lpsz_class_name: reg_class.as_ptr(),
        h_icon_sm: 0,
    };
    assert_ne!(unsafe { win64_register_class_ex_a(&wcx) }, 0);

    let cap = Box::new(AnsiCreateCapture {
        lp_create_params: AtomicUsize::new(0),
        lpsz_name: AtomicUsize::new(0),
        lpsz_class: AtomicUsize::new(0),
        cx: std::sync::atomic::AtomicI32::new(0),
        cy: std::sync::atomic::AtomicI32::new(0),
        dw_ex_style: std::sync::atomic::AtomicU32::new(0),
    });
    let cap_ptr = (&*cap as *const AnsiCreateCapture) as *mut c_void;

    let hwnd = unsafe {
        win64_create_window_ex_a(
            0x0004_0000,
            lookup_class.as_ptr(),
            long_title.as_ptr(),
            WS_OVERLAPPEDWINDOW,
            10,
            20,
            800,
            600,
            0,
            0,
            0x14000_0000,
            cap_ptr,
        )
    };
    assert_ne!(hwnd, 0);
    assert_eq!(
        cap.lp_create_params.load(Ordering::SeqCst),
        cap_ptr as usize
    );
    assert_eq!(
        cap.lpsz_name.load(Ordering::SeqCst),
        long_title.as_ptr() as usize
    );
    assert_eq!(
        cap.lpsz_class.load(Ordering::SeqCst),
        lookup_class.as_ptr() as usize
    );
    assert_eq!(cap.cx.load(Ordering::SeqCst), 800);
    assert_eq!(cap.cy.load(Ordering::SeqCst), 600);
    assert_eq!(cap.dw_ex_style.load(Ordering::SeqCst), 0x0004_0000);
    assert_eq!(
        win64_get_window_long_ptr_w(hwnd, GWLP_USERDATA),
        cap_ptr as isize
    );
    assert_eq!(win64_destroy_window(hwnd), 1);

    // 2. On Windows x86_64, invoke `CreateWindowExA` through the TLS bridge trampoline to verify
    //    argument 12 (`lp_param`) reaches `CREATESTRUCTA::lp_create_params` intact.
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        use nyxia_hle::tls_bridge::{GuestTlsExecScope, slot0_bridge_available, wrap_host_thunk};
        assert!(slot0_bridge_available());
        let stub = wrap_host_thunk(win64_create_window_ex_a as *const () as usize);
        assert_ne!(stub, 0);
        let bridged_create: nyxia_hle::nyxia_guest_fn_ptr!(
            unsafe extern "win64" fn(
                u32,
                *const u8,
                *const u8,
                u32,
                i32,
                i32,
                i32,
                i32,
                isize,
                isize,
                isize,
                *mut c_void,
            ) -> isize
        ) = unsafe { std::mem::transmute(stub) };

        let _tls_guard = ctx.modules().enter_guest_static_tls().unwrap();
        let cap2 = Box::new(AnsiCreateCapture {
            lp_create_params: AtomicUsize::new(0),
            lpsz_name: AtomicUsize::new(0),
            lpsz_class: AtomicUsize::new(0),
            cx: std::sync::atomic::AtomicI32::new(0),
            cy: std::sync::atomic::AtomicI32::new(0),
            dw_ex_style: std::sync::atomic::AtomicU32::new(0),
        });
        let cap2_ptr = (&*cap2 as *const AnsiCreateCapture) as *mut c_void;
        let class_z = b"BridgedAnsiClass\0";
        let title_z = b"BridgedAnsiTitle\0";
        let wcx2 = WNDCLASSEXA {
            lpsz_class_name: class_z.as_ptr(),
            ..wcx
        };
        assert_ne!(unsafe { win64_register_class_ex_a(&wcx2) }, 0);

        let hwnd2 = {
            let _exec = GuestTlsExecScope::enter();
            unsafe {
                bridged_create(
                    0x0000_0100,
                    class_z.as_ptr(),
                    title_z.as_ptr(),
                    WS_OVERLAPPEDWINDOW,
                    1,
                    2,
                    1280,
                    720,
                    0,
                    0,
                    0x14000_0000,
                    cap2_ptr,
                )
            }
        };
        assert_ne!(hwnd2, 0);
        assert_eq!(
            cap2.lp_create_params.load(Ordering::SeqCst),
            cap2_ptr as usize,
            "arg 12 (lp_param) must survive the Win64 TLS bridge trampoline"
        );
        assert_eq!(
            cap2.lpsz_name.load(Ordering::SeqCst),
            title_z.as_ptr() as usize
        );
        assert_eq!(
            cap2.lpsz_class.load(Ordering::SeqCst),
            class_z.as_ptr() as usize
        );
        assert_eq!(cap2.cx.load(Ordering::SeqCst), 1280);
        assert_eq!(cap2.cy.load(Ordering::SeqCst), 720);
        assert_eq!(win64_destroy_window(hwnd2), 1);
    }

    let _ = std::fs::remove_dir_all(&dir);
}
