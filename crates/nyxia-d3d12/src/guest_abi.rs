//! Guest Win64 ABI selection for D3D12/DXGI COM vtables and function-pointer types.
//!
//! On `x86_64` these macros expand to `extern "win64"`, matching guest PE32+ COM calls.
//! On other host architectures `extern "win64"` is not a supported rustc ABI, so the
//! macros expand to a compile-only `extern "C"` stand-in. Guest entry points refuse
//! to transmute or call mapped AMD64 code on those hosts; the stand-in is never a
//! guest thunk calling convention.

/// Function-pointer / vtable slot type using the guest ABI on x86_64.
#[cfg(target_arch = "x86_64")]
#[macro_export]
macro_rules! nyxia_guest_fn_ptr {
    (unsafe extern "win64" fn $($rest:tt)*) => {
        unsafe extern "win64" fn $($rest)*
    };
    (extern "win64" fn $($rest:tt)*) => {
        extern "win64" fn $($rest)*
    };
}

/// Function-pointer / vtable slot type using the guest ABI on x86_64.
#[cfg(not(target_arch = "x86_64"))]
#[macro_export]
macro_rules! nyxia_guest_fn_ptr {
    (unsafe extern "win64" fn $($rest:tt)*) => {
        unsafe extern "C" fn $($rest)*
    };
    (extern "win64" fn $($rest:tt)*) => {
        extern "C" fn $($rest)*
    };
}

/// Guest-ABI function item. Expands to `win64` on x86_64 and a compile-only `C`
/// stand-in on other hosts.
#[macro_export]
macro_rules! nyxia_guest_fn {
    (
        $(#[$meta:meta])*
        $vis:vis unsafe extern "win64" fn $name:ident ($($args:tt)*) $(-> $ret:ty)? $body:block
    ) => {
        #[cfg(target_arch = "x86_64")]
        $(#[$meta])*
        $vis unsafe extern "win64" fn $name($($args)*) $(-> $ret)? $body

        #[cfg(not(target_arch = "x86_64"))]
        $(#[$meta])*
        $vis unsafe extern "C" fn $name($($args)*) $(-> $ret)? $body
    };
    (
        $(#[$meta:meta])*
        $vis:vis extern "win64" fn $name:ident ($($args:tt)*) $(-> $ret:ty)? $body:block
    ) => {
        #[cfg(target_arch = "x86_64")]
        $(#[$meta])*
        $vis extern "win64" fn $name($($args)*) $(-> $ret)? $body

        #[cfg(not(target_arch = "x86_64"))]
        $(#[$meta])*
        $vis extern "C" fn $name($($args)*) $(-> $ret)? $body
    };
}
