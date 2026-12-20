//! Clean-room UCRT `api-ms-win-crt-math-*` HLE exports.

use std::num::FpCategory;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::exports::ExportRegistry;

use super::{ERANGE, set_errno_val};

const FP_INFINITE: i16 = 1;
const FP_NAN: i16 = 2;
const FP_NORMAL: i16 = -1;
const FP_SUBNORMAL: i16 = -2;
const FP_ZERO: i16 = 0;

static USER_MATHERR_HANDLER: AtomicUsize = AtomicUsize::new(0);

nyxia_guest_fn! {
unsafe extern "win64" fn win64_sin(x: f64) -> f64 {
    x.sin()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_sinf(x: f32) -> f32 {
    x.sin()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_cos(x: f64) -> f64 {
    x.cos()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_cosf(x: f32) -> f32 {
    x.cos()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_tan(x: f64) -> f64 {
    x.tan()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_tanf(x: f32) -> f32 {
    x.tan()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_asin(x: f64) -> f64 {
    x.asin()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_asinf(x: f32) -> f32 {
    x.asin()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_acos(x: f64) -> f64 {
    x.acos()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_acosf(x: f32) -> f32 {
    x.acos()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_atan(x: f64) -> f64 {
    x.atan()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_atanf(x: f32) -> f32 {
    x.atan()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_atan2(y: f64, x: f64) -> f64 {
    y.atan2(x)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_atan2f(y: f32, x: f32) -> f32 {
    y.atan2(x)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_exp(x: f64) -> f64 {
    x.exp()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_expf(x: f32) -> f32 {
    x.exp()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_exp2(x: f64) -> f64 {
    x.exp2()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_exp2f(x: f32) -> f32 {
    x.exp2()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_log(x: f64) -> f64 {
    x.ln()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_logf(x: f32) -> f32 {
    x.ln()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_log2(x: f64) -> f64 {
    x.log2()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_log2f(x: f32) -> f32 {
    x.log2()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_log10f(x: f32) -> f32 {
    x.log10()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_pow(x: f64, y: f64) -> f64 {
    x.powf(y)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_powf(x: f32, y: f32) -> f32 {
    x.powf(y)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_fmod(x: f64, y: f64) -> f64 {
    x % y
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_fmodf(x: f32, y: f32) -> f32 {
    x % y
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_ceilf(x: f32) -> f32 {
    x.ceil()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_cbrtf(x: f32) -> f32 {
    x.cbrt()
}
}

nyxia_guest_fn! {
/// Clean-room `erff(x)` using Abramowitz & Stegun 7.1.26 rational approximation
/// in `f64` for full `f32` precision.
unsafe extern "win64" fn win64_erff(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x.is_infinite() {
        return if x.is_sign_negative() { -1.0 } else { 1.0 };
    }
    if x == 0.0 {
        return x;
    }
    let sign = if x < 0.0 { -1.0_f64 } else { 1.0_f64 };
    let ax = (x as f64).abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let y = 1.0 - poly * (-ax * ax).exp();
    (sign * y) as f32
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_sinhf(x: f32) -> f32 {
    x.sinh()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_lroundf(x: f32) -> i32 {
    if x.is_nan() || x >= i32::MAX as f32 {
        return i32::MAX;
    }
    if x <= i32::MIN as f32 {
        return i32::MIN;
    }
    x.round() as i32
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_modf(x: f64, iptr: *mut f64) -> f64 {
    if x.is_nan() {
        if !iptr.is_null() {
            // SAFETY: caller guarantees valid `iptr` when non-null.
            unsafe { *iptr = x };
        }
        return x;
    }
    let int_part = x.trunc();
    if !iptr.is_null() {
        // SAFETY: caller guarantees valid `iptr` when non-null.
        unsafe { *iptr = int_part };
    }
    if x.is_infinite() {
        return 0.0_f64.copysign(x);
    }
    (x - int_part).copysign(x)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_modff(x: f32, iptr: *mut f32) -> f32 {
    if x.is_nan() {
        if !iptr.is_null() {
            // SAFETY: caller guarantees valid `iptr` when non-null.
            unsafe { *iptr = x };
        }
        return x;
    }
    let int_part = x.trunc();
    if !iptr.is_null() {
        // SAFETY: caller guarantees valid `iptr` when non-null.
        unsafe { *iptr = int_part };
    }
    if x.is_infinite() {
        return 0.0_f32.copysign(x);
    }
    (x - int_part).copysign(x)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_nextafterf(x: f32, y: f32) -> f32 {
    if x.is_nan() || y.is_nan() {
        return x + y;
    }
    if x == y {
        return y;
    }
    if x == 0.0 {
        let min_sub = f32::from_bits(1);
        return if y > 0.0 { min_sub } else { -min_sub };
    }
    let bits = x.to_bits();
    let next_bits = if (x < y) == (x > 0.0) {
        bits + 1
    } else {
        bits - 1
    };
    f32::from_bits(next_bits)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_nexttowardf(x: f32, y: f64) -> f32 {
    if x.is_nan() || y.is_nan() {
        return f32::NAN;
    }
    let xd = x as f64;
    if xd == y {
        return y as f32;
    }
    if x == 0.0 {
        let min_sub = f32::from_bits(1);
        return if y > 0.0 { min_sub } else { -min_sub };
    }
    let bits = x.to_bits();
    let next_bits = if (xd < y) == (x > 0.0) {
        bits + 1
    } else {
        bits - 1
    };
    f32::from_bits(next_bits)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_remainderf(x: f32, y: f32) -> f32 {
    if x.is_nan() || y.is_nan() || x.is_infinite() || y == 0.0 {
        return f32::NAN;
    }
    if y.is_infinite() {
        return x;
    }
    let q = (x / y).round_ties_even();
    let r = x - q * y;
    if r == 0.0 { 0.0_f32.copysign(x) } else { r }
}
}

fn classify_to_crt(cat: FpCategory) -> i16 {
    match cat {
        FpCategory::Nan => FP_NAN,
        FpCategory::Infinite => FP_INFINITE,
        FpCategory::Zero => FP_ZERO,
        FpCategory::Subnormal => FP_SUBNORMAL,
        FpCategory::Normal => FP_NORMAL,
    }
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_dtest(px: *const f64) -> i16 {
    if px.is_null() {
        return FP_NAN;
    }
    // SAFETY: caller guarantees `px` points to a readable `f64`.
    let x = unsafe { *px };
    classify_to_crt(x.classify())
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_fdtest(px: *const f32) -> i16 {
    if px.is_null() {
        return FP_NAN;
    }
    // SAFETY: caller guarantees `px` points to a readable `f32`.
    let x = unsafe { *px };
    classify_to_crt(x.classify())
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_fdsign(x: f32) -> i32 {
    if (x.to_bits() & 0x8000_0000) != 0 {
        0x8000
    } else {
        0
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_setusermatherr(handler: usize) {
    USER_MATHERR_HANDLER.store(handler, Ordering::Relaxed);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_dsign(x: f64) -> i32 {
    if x.is_sign_negative() { 0x8000 } else { 0 }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_isnan(x: f64) -> i32 {
    i32::from(x.is_nan())
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_ceil(x: f64) -> f64 {
    x.ceil()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_floor(x: f64) -> f64 {
    x.floor()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_sqrt(x: f64) -> f64 {
    x.sqrt()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_sqrtf(x: f32) -> f32 {
    x.sqrt()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_sinh(x: f64) -> f64 {
    x.sinh()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_cosh(x: f64) -> f64 {
    x.cosh()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_expm1(x: f64) -> f64 {
    x.exp_m1()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_log1p(x: f64) -> f64 {
    x.ln_1p()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_frexp(x: f64, expptr: *mut i32) -> f64 {
    if x == 0.0 || x.is_nan() || x.is_infinite() {
        if !expptr.is_null() {
            // SAFETY: caller guarantees `expptr` is writable when non-null.
            unsafe { *expptr = 0 };
        }
        return x;
    }
    let bits = x.to_bits();
    let sign = bits & (1u64 << 63);
    let mut exp = ((bits >> 52) & 0x7FF) as i32;
    let mut mant = bits & ((1u64 << 52) - 1);
    if exp == 0 {
        // Subnormal: normalize mantissa
        exp = 1;
        while (mant & (1u64 << 52)) == 0 {
            mant <<= 1;
            exp -= 1;
        }
        mant &= (1u64 << 52) - 1;
    }
    if !expptr.is_null() {
        // SAFETY: caller guarantees `expptr` is writable when non-null.
        unsafe { *expptr = exp - 1022 };
    }
    f64::from_bits(sign | (1022u64 << 52) | mant)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_ldexp(x: f64, exp: i32) -> f64 {
    if x == 0.0 || x.is_nan() || x.is_infinite() || exp == 0 {
        return x;
    }
    let mut val = x;
    let mut rem = exp;
    let step_up = f64::from_bits((1023u64 + 512) << 52); // 2^512
    let step_down = f64::from_bits((1023u64 - 512) << 52); // 2^-512
    let mut steps = 0;
    while rem > 512 && steps < 5 {
        val *= step_up;
        rem -= 512;
        steps += 1;
    }
    while rem < -512 && steps < 5 {
        val *= step_down;
        rem += 512;
        steps += 1;
    }
    if rem > 512 {
        val *= f64::INFINITY;
    } else if rem < -512 {
        val *= 0.0;
    } else if rem != 0 {
        val *= f64::from_bits(((1023i32 + rem) as u64) << 52);
    }
    if val.is_infinite() || val == 0.0 {
        set_errno_val(ERANGE);
    }
    val
}
}

/// Register all 54 `api-ms-win-crt-math-*` exports on `ucrtbase`.
pub(super) fn register(registry: &mut ExportRegistry) {
    let fns: [(&str, usize); 54] = [
        ("sin", win64_sin as *const () as usize),
        ("sinf", win64_sinf as *const () as usize),
        ("cos", win64_cos as *const () as usize),
        ("cosf", win64_cosf as *const () as usize),
        ("tan", win64_tan as *const () as usize),
        ("tanf", win64_tanf as *const () as usize),
        ("asin", win64_asin as *const () as usize),
        ("asinf", win64_asinf as *const () as usize),
        ("acos", win64_acos as *const () as usize),
        ("acosf", win64_acosf as *const () as usize),
        ("atan", win64_atan as *const () as usize),
        ("atanf", win64_atanf as *const () as usize),
        ("atan2", win64_atan2 as *const () as usize),
        ("atan2f", win64_atan2f as *const () as usize),
        ("exp", win64_exp as *const () as usize),
        ("expf", win64_expf as *const () as usize),
        ("exp2", win64_exp2 as *const () as usize),
        ("exp2f", win64_exp2f as *const () as usize),
        ("expm1", win64_expm1 as *const () as usize),
        ("log", win64_log as *const () as usize),
        ("logf", win64_logf as *const () as usize),
        ("log1p", win64_log1p as *const () as usize),
        ("log2", win64_log2 as *const () as usize),
        ("log2f", win64_log2f as *const () as usize),
        ("log10f", win64_log10f as *const () as usize),
        ("pow", win64_pow as *const () as usize),
        ("powf", win64_powf as *const () as usize),
        ("fmod", win64_fmod as *const () as usize),
        ("fmodf", win64_fmodf as *const () as usize),
        ("ceil", win64_ceil as *const () as usize),
        ("ceilf", win64_ceilf as *const () as usize),
        ("floor", win64_floor as *const () as usize),
        ("sqrt", win64_sqrt as *const () as usize),
        ("sqrtf", win64_sqrtf as *const () as usize),
        ("cbrtf", win64_cbrtf as *const () as usize),
        ("erff", win64_erff as *const () as usize),
        ("sinh", win64_sinh as *const () as usize),
        ("sinhf", win64_sinhf as *const () as usize),
        ("cosh", win64_cosh as *const () as usize),
        ("lroundf", win64_lroundf as *const () as usize),
        ("modf", win64_modf as *const () as usize),
        ("modff", win64_modff as *const () as usize),
        ("frexp", win64_frexp as *const () as usize),
        ("ldexp", win64_ldexp as *const () as usize),
        ("nextafterf", win64_nextafterf as *const () as usize),
        ("nexttowardf", win64_nexttowardf as *const () as usize),
        ("remainderf", win64_remainderf as *const () as usize),
        ("_dtest", win64_dtest as *const () as usize),
        ("_fdtest", win64_fdtest as *const () as usize),
        ("_dsign", win64_dsign as *const () as usize),
        ("_ldsign", win64_dsign as *const () as usize),
        ("_fdsign", win64_fdsign as *const () as usize),
        ("_isnan", win64_isnan as *const () as usize),
        (
            "__setusermatherr",
            win64_setusermatherr as *const () as usize,
        ),
    ];
    for (name, addr) in fns {
        registry.register_fn("ucrtbase", name, addr);
    }
}
