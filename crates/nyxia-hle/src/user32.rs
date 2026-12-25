//! Clean-room virtual headless `user32.dll` window & message loop HLE.

use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicIsize, AtomicU16, Ordering};

use crate::exports::ExportRegistry;
use crate::kernel::KernelContext;

/// Win32 `WM_CREATE` message.
pub const WM_CREATE: u32 = 0x0001;
/// Win32 `WM_DESTROY` message.
pub const WM_DESTROY: u32 = 0x0002;
/// Win32 `WM_PAINT` message.
pub const WM_PAINT: u32 = 0x000F;
/// Win32 `WM_QUIT` message.
pub const WM_QUIT: u32 = 0x0012;
/// Win32 `GWLP_USERDATA` index for `GetWindowLongPtrW`/`SetWindowLongPtrW`.
pub const GWLP_USERDATA: i32 = -21;
/// `PM_REMOVE` flag for `PeekMessageW`.
pub const PM_REMOVE: u32 = 0x0001;
/// `WS_OVERLAPPEDWINDOW` style mask.
pub const WS_OVERLAPPEDWINDOW: u32 = 0x00CF_0000;
/// `WS_CAPTION` style bit.
pub const WS_CAPTION: u32 = 0x00C0_0000;
/// `WS_THICKFRAME` style bit.
pub const WS_THICKFRAME: u32 = 0x0004_0000;

/// Win32 `RECT` (`#[repr(C)]`, 16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RECT {
    /// Left edge.
    pub left: i32,
    /// Top edge.
    pub top: i32,
    /// Right edge.
    pub right: i32,
    /// Bottom edge.
    pub bottom: i32,
}

/// Win32 `POINT` (`#[repr(C)]`, 8 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct POINT {
    /// X coordinate.
    pub x: i32,
    /// Y coordinate.
    pub y: i32,
}

/// Win64 `MSG` (`#[repr(C)]`, 48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MSG {
    /// Target window handle (`HWND`).
    pub hwnd: isize,
    /// Message identifier (`WM_*`).
    pub message: u32,
    /// First message parameter (`WPARAM`).
    pub wparam: usize,
    /// Second message parameter (`LPARAM`).
    pub lparam: isize,
    /// Message timestamp.
    pub time: u32,
    /// Cursor position.
    pub pt: POINT,
}

/// Win64 `WNDCLASSEXW` (`#[repr(C)]`, 80 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct WNDCLASSEXW {
    /// Size of this structure in bytes.
    pub cb_size: u32,
    /// Class styles.
    pub style: u32,
    /// Window procedure (`WNDPROC`).
    pub lpfn_wnd_proc: usize,
    /// Extra class bytes.
    pub cb_cls_extra: i32,
    /// Extra window bytes.
    pub cb_wnd_extra: i32,
    /// Module instance (`HINSTANCE`).
    pub h_instance: isize,
    /// Icon handle.
    pub h_icon: isize,
    /// Cursor handle.
    pub h_cursor: isize,
    /// Background brush handle.
    pub hbr_background: isize,
    /// Menu resource name.
    pub lpsz_menu_name: *const u16,
    /// Class name.
    pub lpsz_class_name: *const u16,
    /// Small icon handle.
    pub h_icon_sm: isize,
}

/// Win64 `WNDCLASSEXA` (`#[repr(C)]`, 80 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct WNDCLASSEXA {
    /// Size of this structure in bytes.
    pub cb_size: u32,
    /// Class styles.
    pub style: u32,
    /// Window procedure (`WNDPROC`).
    pub lpfn_wnd_proc: usize,
    /// Extra class bytes.
    pub cb_cls_extra: i32,
    /// Extra window bytes.
    pub cb_wnd_extra: i32,
    /// Module instance (`HINSTANCE`).
    pub h_instance: isize,
    /// Icon handle.
    pub h_icon: isize,
    /// Cursor handle.
    pub h_cursor: isize,
    /// Background brush handle.
    pub hbr_background: isize,
    /// Menu resource name (ANSI).
    pub lpsz_menu_name: *const u8,
    /// Class name (ANSI).
    pub lpsz_class_name: *const u8,
    /// Small icon handle.
    pub h_icon_sm: isize,
}

/// Win64 `CREATESTRUCTW` (`#[repr(C)]`, 80 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CREATESTRUCTW {
    /// Application-defined creation parameter (`lpParam` from `CreateWindowExW`).
    pub lp_create_params: *mut c_void,
    /// Module instance (`HINSTANCE`).
    pub h_instance: isize,
    /// Menu handle (`HMENU`).
    pub h_menu: isize,
    /// Parent window handle (`HWND`).
    pub hwnd_parent: isize,
    /// Window height.
    pub cy: i32,
    /// Window width.
    pub cx: i32,
    /// Window Y position.
    pub y: i32,
    /// Window X position.
    pub x: i32,
    /// Window style.
    pub style: i32,
    /// Window title.
    pub lpsz_name: *const u16,
    /// Window class name.
    pub lpsz_class: *const u16,
    /// Extended window style.
    pub dw_ex_style: u32,
}

/// Win64 `CREATESTRUCTA` (`#[repr(C)]`, 80 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CREATESTRUCTA {
    /// Application-defined creation parameter (`lpParam` from `CreateWindowExA`).
    pub lp_create_params: *mut c_void,
    /// Module instance (`HINSTANCE`).
    pub h_instance: isize,
    /// Menu handle (`HMENU`).
    pub h_menu: isize,
    /// Parent window handle (`HWND`).
    pub hwnd_parent: isize,
    /// Window height.
    pub cy: i32,
    /// Window width.
    pub cx: i32,
    /// Window Y position.
    pub y: i32,
    /// Window X position.
    pub x: i32,
    /// Window style.
    pub style: i32,
    /// Window title (ANSI).
    pub lpsz_name: *const u8,
    /// Window class name (ANSI).
    pub lpsz_class: *const u8,
    /// Extended window style.
    pub dw_ex_style: u32,
}

const _: () = {
    assert!(std::mem::size_of::<CREATESTRUCTW>() == 80);
    assert!(std::mem::size_of::<CREATESTRUCTA>() == 80);
    assert!(std::mem::offset_of!(CREATESTRUCTA, lp_create_params) == 0x00);
    assert!(std::mem::offset_of!(CREATESTRUCTA, h_instance) == 0x08);
    assert!(std::mem::offset_of!(CREATESTRUCTA, h_menu) == 0x10);
    assert!(std::mem::offset_of!(CREATESTRUCTA, hwnd_parent) == 0x18);
    assert!(std::mem::offset_of!(CREATESTRUCTA, cy) == 0x20);
    assert!(std::mem::offset_of!(CREATESTRUCTA, cx) == 0x24);
    assert!(std::mem::offset_of!(CREATESTRUCTA, y) == 0x28);
    assert!(std::mem::offset_of!(CREATESTRUCTA, x) == 0x2C);
    assert!(std::mem::offset_of!(CREATESTRUCTA, style) == 0x30);
    assert!(std::mem::offset_of!(CREATESTRUCTA, lpsz_name) == 0x38);
    assert!(std::mem::offset_of!(CREATESTRUCTA, lpsz_class) == 0x40);
    assert!(std::mem::offset_of!(CREATESTRUCTA, dw_ex_style) == 0x48);
};

#[derive(Clone, Debug)]
struct WindowClass {
    wnd_proc: usize,
}

#[derive(Clone, Debug)]
struct VirtualWindow {
    width: i32,
    height: i32,
    wnd_proc: usize,
    user_data: isize,
    title: String,
    needs_paint: bool,
    visible: bool,
}

/// Per-`KernelContext` virtual headless window & message queue manager.
pub struct VirtualWindowManager {
    next_atom: AtomicU16,
    next_hwnd: AtomicIsize,
    classes_by_name: Mutex<HashMap<String, (u16, WindowClass)>>,
    classes_by_atom: Mutex<HashMap<u16, WindowClass>>,
    windows: Mutex<HashMap<isize, VirtualWindow>>,
    messages: Mutex<VecDeque<MSG>>,
    quit_code: Mutex<Option<i32>>,
}

impl Default for VirtualWindowManager {
    fn default() -> Self {
        Self::new()
    }
}

impl VirtualWindowManager {
    /// Create a new empty [`VirtualWindowManager`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            next_atom: AtomicU16::new(0xC001),
            next_hwnd: AtomicIsize::new(0x0001_0000),
            classes_by_name: Mutex::new(HashMap::new()),
            classes_by_atom: Mutex::new(HashMap::new()),
            windows: Mutex::new(HashMap::new()),
            messages: Mutex::new(VecDeque::new()),
            quit_code: Mutex::new(None),
        }
    }

    /// Enqueue a [`MSG`] into the virtual message queue.
    pub fn post_message(&self, msg: MSG) {
        self.messages
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back(msg);
    }

    /// Number of currently live virtual windows.
    #[must_use]
    pub fn window_count(&self) -> usize {
        self.windows.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// Recorded `PostQuitMessage` exit code if posted.
    #[must_use]
    pub fn quit_code(&self) -> Option<i32> {
        *self.quit_code.lock().unwrap_or_else(|e| e.into_inner())
    }
}

unsafe fn read_wide_str(ptr: *const u16) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let mut len = 0usize;
    while len < 4096 {
        // SAFETY: Caller guarantees NUL-terminated UTF-16 string.
        let unit = unsafe { *ptr.add(len) };
        if unit == 0 {
            break;
        }
        len += 1;
    }
    // SAFETY: `len` units are valid.
    let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
    Some(String::from_utf16_lossy(slice))
}

fn is_atom(ptr: *const u16) -> Option<u16> {
    let addr = ptr as usize;
    if addr != 0 && addr <= 0xFFFF {
        Some(addr as u16)
    } else {
        None
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `user32.dll!RegisterClassExW`.
///
/// # Safety
/// `lpwcx` must point to a valid [`WNDCLASSEXW`].
pub unsafe extern "win64" fn win64_register_class_ex_w(lpwcx: *const WNDCLASSEXW) -> u16 {
    let Some(ctx) = KernelContext::current() else {
        return 0;
    };
    if lpwcx.is_null() {
        return 0;
    }
    // SAFETY: Checked non-null.
    let wcx = unsafe { &*lpwcx };
    let Some(name) = (unsafe { read_wide_str(wcx.lpsz_class_name) }) else {
        return 0;
    };
    let atom = ctx.user32().next_atom.fetch_add(1, Ordering::Relaxed);
    let cls = WindowClass {
        wnd_proc: wcx.lpfn_wnd_proc,
    };
    ctx.user32()
        .classes_by_name
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(name, (atom, cls.clone()));
    ctx.user32()
        .classes_by_atom
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(atom, cls);
    atom
}
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `user32.dll!CreateWindowExW`.
///
/// # Safety
/// `lp_class_name` must be a valid atom or NUL-terminated UTF-16 string.
pub unsafe extern "win64" fn win64_create_window_ex_w(
    dw_ex_style: u32,
    lp_class_name: *const u16,
    lp_window_name: *const u16,
    dw_style: u32,
    x: i32,
    y: i32,
    n_width: i32,
    n_height: i32,
    hwnd_parent: isize,
    h_menu: isize,
    h_instance: isize,
    lp_param: *mut c_void,
) -> isize {
    let Some(ctx) = KernelContext::current() else {
        return 0;
    };
    let wnd_proc = if let Some(atom) = is_atom(lp_class_name) {
        ctx.user32()
            .classes_by_atom
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&atom)
            .map(|c| c.wnd_proc)
            .unwrap_or(0)
    } else if let Some(name) = unsafe { read_wide_str(lp_class_name) } {
        ctx.user32()
            .classes_by_name
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&name)
            .map(|(_, c)| c.wnd_proc)
            .unwrap_or(0)
    } else {
        0
    };

    let width = if n_width <= 0 { 1280 } else { n_width };
    let height = if n_height <= 0 { 720 } else { n_height };
    let title = unsafe { read_wide_str(lp_window_name) }.unwrap_or_default();
    let hwnd = ctx.user32().next_hwnd.fetch_add(16, Ordering::Relaxed);
    ctx.user32()
        .windows
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(
            hwnd,
            VirtualWindow {
                width,
                height,
                wnd_proc,
                user_data: 0,
                title,
                needs_paint: false,
                visible: false,
            },
        );
    if wnd_proc != 0 && crate::error::may_invoke_guest_callback(wnd_proc) {
        let create_struct = CREATESTRUCTW {
            lp_create_params: lp_param,
            h_instance,
            h_menu,
            hwnd_parent,
            cy: height,
            cx: width,
            y,
            x,
            style: dw_style as i32,
            lpsz_name: lp_window_name,
            lpsz_class: lp_class_name,
            dw_ex_style,
        };
        type WndProcFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(isize, u32, usize, isize) -> isize);
        // SAFETY: `wnd_proc` was registered via `RegisterClassExW`.
        let proc: WndProcFn = unsafe { std::mem::transmute(wnd_proc) };
        let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
        let res = unsafe { proc(hwnd, WM_CREATE, 0, (&raw const create_struct) as isize) };
        if res == -1 {
            ctx.user32()
                .windows
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&hwnd);
            return 0;
        }
    }
    hwnd
}
}

unsafe fn read_ansi_str(ptr: *const u8) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let mut len = 0usize;
    while len < 4096 {
        // SAFETY: Caller guarantees NUL-terminated ANSI string.
        let b = unsafe { *ptr.add(len) };
        if b == 0 {
            break;
        }
        len += 1;
    }
    // SAFETY: `len` bytes are valid.
    let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
    Some(String::from_utf8_lossy(slice).into_owned())
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `user32.dll!RegisterClassExA`.
///
/// # Safety
/// `lpwcx` must point to a valid [`WNDCLASSEXA`].
pub unsafe extern "win64" fn win64_register_class_ex_a(lpwcx: *const WNDCLASSEXA) -> u16 {
    let Some(ctx) = KernelContext::current() else {
        return 0;
    };
    if lpwcx.is_null() {
        return 0;
    }
    // SAFETY: `lpwcx` is non-null and valid per caller contract.
    let wc = unsafe { &*lpwcx };
    let name = unsafe { read_ansi_str(wc.lpsz_class_name) }.unwrap_or_default();
    let atom = ctx.user32().next_atom.fetch_add(1, Ordering::Relaxed);
    let cls = WindowClass {
        wnd_proc: wc.lpfn_wnd_proc,
    };
    ctx.user32()
        .classes_by_name
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(name, (atom, cls.clone()));
    ctx.user32()
        .classes_by_atom
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(atom, cls);
    atom
}
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `user32.dll!CreateWindowExA`.
///
/// # Safety
/// `lp_class_name` must be a valid atom or NUL-terminated ANSI string.
#[allow(clippy::too_many_arguments)]
pub unsafe extern "win64" fn win64_create_window_ex_a(
    dw_ex_style: u32,
    lp_class_name: *const u8,
    lp_window_name: *const u8,
    dw_style: u32,
    x: i32,
    y: i32,
    n_width: i32,
    n_height: i32,
    hwnd_parent: isize,
    h_menu: isize,
    h_instance: isize,
    lp_param: *mut c_void,
) -> isize {
    let Some(ctx) = KernelContext::current() else {
        return 0;
    };
    let wnd_proc = if let Some(atom) = is_atom(lp_class_name.cast::<u16>()) {
        ctx.user32()
            .classes_by_atom
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&atom)
            .map(|c| c.wnd_proc)
            .unwrap_or(0)
    } else if let Some(name) = unsafe { read_ansi_str(lp_class_name) } {
        ctx.user32()
            .classes_by_name
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&name)
            .map(|(_, c)| c.wnd_proc)
            .unwrap_or(0)
    } else {
        0
    };

    let width = if n_width <= 0 { 1280 } else { n_width };
    let height = if n_height <= 0 { 720 } else { n_height };
    let title = unsafe { read_ansi_str(lp_window_name) }.unwrap_or_default();
    let hwnd = ctx.user32().next_hwnd.fetch_add(16, Ordering::Relaxed);
    ctx.user32()
        .windows
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(
            hwnd,
            VirtualWindow {
                width,
                height,
                wnd_proc,
                user_data: 0,
                title,
                needs_paint: false,
                visible: false,
            },
        );
    if wnd_proc != 0 && crate::error::may_invoke_guest_callback(wnd_proc) {
        let create_struct = CREATESTRUCTA {
            lp_create_params: lp_param,
            h_instance,
            h_menu,
            hwnd_parent,
            cy: height,
            cx: width,
            y,
            x,
            style: dw_style as i32,
            lpsz_name: lp_window_name,
            lpsz_class: lp_class_name,
            dw_ex_style,
        };
        type WndProcFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(isize, u32, usize, isize) -> isize);
        // SAFETY: `wnd_proc` was registered via `RegisterClassExA`.
        let proc: WndProcFn = unsafe { std::mem::transmute(wnd_proc) };
        let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
        let res = unsafe { proc(hwnd, WM_CREATE, 0, (&raw const create_struct) as isize) };
        if res == -1 {
            ctx.user32()
                .windows
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&hwnd);
            return 0;
        }
    }
    hwnd
}
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `user32.dll!DestroyWindow`.
pub extern "win64" fn win64_destroy_window(hwnd: isize) -> i32 {
    let Some(ctx) = KernelContext::current() else {
        return 0;
    };
    let wnd_proc = ctx
        .user32()
        .windows
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&hwnd)
        .map(|w| w.wnd_proc);
    let Some(wnd_proc) = wnd_proc else {
        return 0;
    };
    if wnd_proc != 0 && crate::error::may_invoke_guest_callback(wnd_proc) {
        type WndProcFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(isize, u32, usize, isize) -> isize);
        // SAFETY: `wnd_proc` was registered via `RegisterClassExW`.
        let proc: WndProcFn = unsafe { std::mem::transmute(wnd_proc) };
        let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
        unsafe { proc(hwnd, WM_DESTROY, 0, 0) };
    }
    ctx.user32()
        .windows
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&hwnd);
    1
}
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `user32.dll!ShowWindow`.
pub extern "win64" fn win64_show_window(hwnd: isize, n_cmd_show: i32) -> i32 {
    let Some(ctx) = KernelContext::current() else {
        return 0;
    };
    let mut guard = ctx
        .user32()
        .windows
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Some(win) = guard.get_mut(&hwnd) else {
        return 0;
    };
    let was_visible = win.visible;
    win.visible = n_cmd_show != 0;
    if win.visible {
        win.needs_paint = true;
    }
    i32::from(was_visible)
}
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `user32.dll!SetWindowLongPtrW` (and `SetWindowLongPtrA`).
pub extern "win64" fn win64_set_window_long_ptr_w(
    hwnd: isize,
    n_index: i32,
    dw_new_long: isize,
) -> isize {
    let Some(ctx) = KernelContext::current() else {
        return 0;
    };
    let mut guard = ctx
        .user32()
        .windows
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Some(win) = guard.get_mut(&hwnd) else {
        return 0;
    };
    if n_index == GWLP_USERDATA {
        let prev = win.user_data;
        win.user_data = dw_new_long;
        prev
    } else {
        0
    }
}
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `user32.dll!GetWindowLongPtrW` (and `GetWindowLongPtrA`).
pub extern "win64" fn win64_get_window_long_ptr_w(hwnd: isize, n_index: i32) -> isize {
    let Some(ctx) = KernelContext::current() else {
        return 0;
    };
    let guard = ctx
        .user32()
        .windows
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Some(win) = guard.get(&hwnd) else {
        return 0;
    };
    if n_index == GWLP_USERDATA {
        win.user_data
    } else {
        0
    }
}
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `user32.dll!SetWindowTextW`.
///
/// # Safety
/// `lp_string` (if non-null) must be a NUL-terminated UTF-16 string.
pub unsafe extern "win64" fn win64_set_window_text_w(hwnd: isize, lp_string: *const u16) -> i32 {
    let Some(ctx) = KernelContext::current() else {
        return 0;
    };
    let title = unsafe { read_wide_str(lp_string) }.unwrap_or_default();
    let mut guard = ctx
        .user32()
        .windows
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Some(win) = guard.get_mut(&hwnd) else {
        return 0;
    };
    win.title = title;
    1
}
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `user32.dll!ValidateRect`.
pub extern "win64" fn win64_validate_rect(hwnd: isize, _lp_rect: *const RECT) -> i32 {
    let Some(ctx) = KernelContext::current() else {
        return 0;
    };
    let mut guard = ctx
        .user32()
        .windows
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if hwnd == 0 {
        for win in guard.values_mut() {
            win.needs_paint = false;
        }
        return 1;
    }
    let Some(win) = guard.get_mut(&hwnd) else {
        return 0;
    };
    win.needs_paint = false;
    1
}
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `user32.dll!InvalidateRect`.
pub extern "win64" fn win64_invalidate_rect(
    hwnd: isize,
    _lp_rect: *const RECT,
    _b_erase: i32,
) -> i32 {
    let Some(ctx) = KernelContext::current() else {
        return 0;
    };
    let mut guard = ctx
        .user32()
        .windows
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if hwnd == 0 {
        for win in guard.values_mut() {
            win.needs_paint = true;
        }
        return 1;
    }
    let Some(win) = guard.get_mut(&hwnd) else {
        return 0;
    };
    win.needs_paint = true;
    1
}
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `user32.dll!UpdateWindow`.
pub extern "win64" fn win64_update_window(hwnd: isize) -> i32 {
    let Some(ctx) = KernelContext::current() else {
        return 0;
    };
    let guard = ctx
        .user32()
        .windows
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    i32::from(guard.contains_key(&hwnd))
}
}

fn pop_matching_message(
    queue: &mut VecDeque<MSG>,
    hwnd: isize,
    min_filter: u32,
    max_filter: u32,
    remove: bool,
) -> Option<MSG> {
    let matches = |m: &MSG| {
        (hwnd == 0 || m.hwnd == hwnd || m.message == WM_QUIT)
            && ((min_filter == 0 && max_filter == 0)
                || (m.message >= min_filter && m.message <= max_filter))
    };
    let idx = queue.iter().position(matches)?;
    if remove {
        queue.remove(idx)
    } else {
        queue.get(idx).copied()
    }
}

fn pending_paint_msg(
    ctx: &KernelContext,
    hwnd: isize,
    min_filter: u32,
    max_filter: u32,
) -> Option<MSG> {
    if ctx.user32().quit_code().is_some() {
        return None;
    }
    let filter_allows_paint =
        (min_filter == 0 && max_filter == 0) || (WM_PAINT >= min_filter && WM_PAINT <= max_filter);
    if !filter_allows_paint {
        return None;
    }
    let guard = ctx
        .user32()
        .windows
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let target_hwnd = if hwnd == 0 {
        guard
            .iter()
            .find(|(_, w)| w.visible && w.needs_paint)
            .map(|(&h, _)| h)?
    } else {
        let win = guard.get(&hwnd)?;
        if win.visible && win.needs_paint {
            hwnd
        } else {
            return None;
        }
    };
    Some(MSG {
        hwnd: target_hwnd,
        message: WM_PAINT,
        wparam: 0,
        lparam: 0,
        time: 0,
        pt: POINT::default(),
    })
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `user32.dll!PeekMessageW`.
///
/// # Safety
/// `lp_msg` must point to a writable [`MSG`].
pub unsafe extern "win64" fn win64_peek_message_w(
    lp_msg: *mut MSG,
    hwnd: isize,
    w_msg_filter_min: u32,
    w_msg_filter_max: u32,
    w_remove_msg: u32,
) -> i32 {
    let Some(ctx) = KernelContext::current() else {
        return 0;
    };
    if lp_msg.is_null() {
        return 0;
    }
    let remove = (w_remove_msg & PM_REMOVE) != 0;
    let mut queue = ctx
        .user32()
        .messages
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(msg) =
        pop_matching_message(&mut queue, hwnd, w_msg_filter_min, w_msg_filter_max, remove)
    {
        // SAFETY: Checked non-null.
        unsafe { *lp_msg = msg };
        1
    } else {
        drop(queue);
        if let Some(msg) = pending_paint_msg(&ctx, hwnd, w_msg_filter_min, w_msg_filter_max) {
            // SAFETY: Checked non-null.
            unsafe { *lp_msg = msg };
            1
        } else {
            0
        }
    }
}
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `user32.dll!GetMessageW`.
///
/// # Safety
/// `lp_msg` must point to a writable [`MSG`].
pub unsafe extern "win64" fn win64_get_message_w(
    lp_msg: *mut MSG,
    hwnd: isize,
    w_msg_filter_min: u32,
    w_msg_filter_max: u32,
) -> i32 {
    let Some(ctx) = KernelContext::current() else {
        return 0;
    };
    if lp_msg.is_null() {
        return -1;
    }
    let mut queue = ctx
        .user32()
        .messages
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(msg) =
        pop_matching_message(&mut queue, hwnd, w_msg_filter_min, w_msg_filter_max, true)
    {
        // SAFETY: Checked non-null.
        unsafe { *lp_msg = msg };
        if msg.message == WM_QUIT { 0 } else { 1 }
    } else {
        drop(queue);
        if let Some(msg) = pending_paint_msg(&ctx, hwnd, w_msg_filter_min, w_msg_filter_max) {
            // SAFETY: Checked non-null.
            unsafe { *lp_msg = msg };
            1
        } else {
            // Headless virtual loop: synthesize `WM_QUIT` when queue is drained so `GetMessageW`
            // never deadlocks on a headless runner.
            let code = ctx.user32().quit_code().unwrap_or(0);
            // SAFETY: Checked non-null.
            unsafe {
                *lp_msg = MSG {
                    hwnd,
                    message: WM_QUIT,
                    wparam: code as usize,
                    lparam: 0,
                    time: 0,
                    pt: POINT::default(),
                };
            }
            0
        }
    }
}
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `user32.dll!TranslateMessage`.
pub extern "win64" fn win64_translate_message(_lp_msg: *const MSG) -> i32 {
    1
}
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `user32.dll!DispatchMessageW`.
///
/// # Safety
/// If `lp_msg` is non-null and its target window has a valid `WNDPROC` pointer,
/// that `WNDPROC` is invoked with Win64 ABI.
pub unsafe extern "win64" fn win64_dispatch_message_w(lp_msg: *const MSG) -> isize {
    if lp_msg.is_null() {
        return 0;
    }
    // SAFETY: Checked non-null.
    let msg = unsafe { *lp_msg };
    let Some(ctx) = KernelContext::current() else {
        return 0;
    };
    let wnd_proc = ctx
        .user32()
        .windows
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&msg.hwnd)
        .map(|w| w.wnd_proc)
        .unwrap_or(0);
    if wnd_proc != 0 && crate::error::may_invoke_guest_callback(wnd_proc) {
        type WndProcFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(isize, u32, usize, isize) -> isize);
        // SAFETY: `wnd_proc` was registered via `RegisterClassExW`.
        let proc: WndProcFn = unsafe { std::mem::transmute(wnd_proc) };
        let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
        unsafe { proc(msg.hwnd, msg.message, msg.wparam, msg.lparam) }
    } else {
        if msg.message == WM_PAINT && msg.hwnd != 0 {
            win64_validate_rect(msg.hwnd, std::ptr::null());
        }
        0
    }
}
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `user32.dll!DefWindowProcW`.
pub extern "win64" fn win64_def_window_proc_w(
    hwnd: isize,
    msg: u32,
    _wparam: usize,
    _lparam: isize,
) -> isize {
    if msg == WM_PAINT && hwnd != 0 {
        win64_validate_rect(hwnd, std::ptr::null());
    } else if msg == WM_DESTROY {
        win64_post_quit_message(0);
    }
    0
}
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `user32.dll!GetClientRect`.
///
/// # Safety
/// `lp_rect` must point to a writable [`RECT`].
pub unsafe extern "win64" fn win64_get_client_rect(hwnd: isize, lp_rect: *mut RECT) -> i32 {
    if lp_rect.is_null() {
        return 0;
    }
    let Some(ctx) = KernelContext::current() else {
        return 0;
    };
    let guard = ctx
        .user32()
        .windows
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Some(win) = guard.get(&hwnd) else {
        return 0;
    };
    // SAFETY: Checked non-null.
    unsafe {
        *lp_rect = RECT {
            left: 0,
            top: 0,
            right: win.width,
            bottom: win.height,
        };
    }
    1
}
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `user32.dll!AdjustWindowRect`.
///
/// # Safety
/// `lp_rect` must point to a writable [`RECT`].
pub unsafe extern "win64" fn win64_adjust_window_rect(
    lp_rect: *mut RECT,
    dw_style: u32,
    b_menu: i32,
) -> i32 {
    if lp_rect.is_null() {
        return 0;
    }
    // SAFETY: Checked non-null.
    let rect = unsafe { &mut *lp_rect };
    if (dw_style & WS_THICKFRAME) != 0 {
        rect.left -= 8;
        rect.right += 8;
        rect.bottom += 8;
    }
    if (dw_style & WS_CAPTION) != 0 {
        rect.top -= 30;
    }
    if b_menu != 0 {
        rect.top -= 20;
    }
    1
}
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `user32.dll!PostQuitMessage`.
pub extern "win64" fn win64_post_quit_message(n_exit_code: i32) {
    if let Some(ctx) = KernelContext::current() {
        *ctx.user32()
            .quit_code
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(n_exit_code);
        ctx.user32().post_message(MSG {
            hwnd: 0,
            message: WM_QUIT,
            wparam: n_exit_code as usize,
            lparam: 0,
            time: 0,
            pt: POINT::default(),
        });
    }
}
}

/// Register virtual headless `user32.dll` exports on `registry`.
pub fn register_user32_exports(registry: &mut ExportRegistry) {
    let m = "user32";
    registry.register_fn(
        m,
        "RegisterClassExW",
        win64_register_class_ex_w as *const () as usize,
    );
    registry.register_fn(
        m,
        "RegisterClassExA",
        win64_register_class_ex_a as *const () as usize,
    );
    registry.register_fn(
        m,
        "CreateWindowExW",
        win64_create_window_ex_w as *const () as usize,
    );
    registry.register_fn(
        m,
        "CreateWindowExA",
        win64_create_window_ex_a as *const () as usize,
    );
    registry.register_fn(
        m,
        "DestroyWindow",
        win64_destroy_window as *const () as usize,
    );
    registry.register_fn(m, "ShowWindow", win64_show_window as *const () as usize);
    registry.register_fn(m, "UpdateWindow", win64_update_window as *const () as usize);
    registry.register_fn(
        m,
        "SetWindowLongPtrW",
        win64_set_window_long_ptr_w as *const () as usize,
    );
    registry.register_fn(
        m,
        "GetWindowLongPtrW",
        win64_get_window_long_ptr_w as *const () as usize,
    );
    registry.register_fn(
        m,
        "SetWindowLongPtrA",
        win64_set_window_long_ptr_w as *const () as usize,
    );
    registry.register_fn(
        m,
        "GetWindowLongPtrA",
        win64_get_window_long_ptr_w as *const () as usize,
    );
    registry.register_fn(
        m,
        "SetWindowTextW",
        win64_set_window_text_w as *const () as usize,
    );
    registry.register_fn(m, "ValidateRect", win64_validate_rect as *const () as usize);
    registry.register_fn(
        m,
        "InvalidateRect",
        win64_invalidate_rect as *const () as usize,
    );
    registry.register_fn(
        m,
        "PeekMessageW",
        win64_peek_message_w as *const () as usize,
    );
    registry.register_fn(
        m,
        "PeekMessageA",
        win64_peek_message_w as *const () as usize,
    );
    registry.register_fn(m, "GetMessageW", win64_get_message_w as *const () as usize);
    registry.register_fn(
        m,
        "TranslateMessage",
        win64_translate_message as *const () as usize,
    );
    registry.register_fn(
        m,
        "DispatchMessageW",
        win64_dispatch_message_w as *const () as usize,
    );
    registry.register_fn(
        m,
        "DispatchMessageA",
        win64_dispatch_message_w as *const () as usize,
    );
    registry.register_fn(
        m,
        "DefWindowProcW",
        win64_def_window_proc_w as *const () as usize,
    );
    registry.register_fn(
        m,
        "DefWindowProcA",
        win64_def_window_proc_w as *const () as usize,
    );
    registry.register_fn(
        m,
        "GetClientRect",
        win64_get_client_rect as *const () as usize,
    );
    registry.register_fn(
        m,
        "AdjustWindowRect",
        win64_adjust_window_rect as *const () as usize,
    );
    registry.register_fn(
        m,
        "PostQuitMessage",
        win64_post_quit_message as *const () as usize,
    );
}
