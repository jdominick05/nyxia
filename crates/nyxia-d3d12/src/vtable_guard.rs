//! Guard slots behind every copied COM vtable. A caller that uses a method index past
//! the end of an interface reaches a stub that names the interface and the index, not
//! whatever the heap holds there.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::{LazyLock, Mutex, PoisonError};

use crate::com::{E_NOTIMPL, HRESULT};

/// Slots appended after the last method of a copied vtable.
pub(crate) const GUARD_SLOTS: usize = 64;

/// Each copy's interface and method count, by the copy's address.
static COPIES: LazyLock<Mutex<HashMap<usize, (&'static str, usize)>>> =
    LazyLock::new(Mutex::default);

/// Calls already reported, by copy and guard index.
static REPORTED: LazyLock<Mutex<HashSet<(usize, usize)>>> = LazyLock::new(Mutex::default);

/// Remember which interface a copy belongs to.
pub(crate) fn register(copy: usize, interface: &'static str, methods: usize) {
    COPIES
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(copy, (interface, methods));
}

struct Guard<const INDEX: usize>;

impl<const INDEX: usize> Guard<INDEX> {
    nyxia_guest_fn! {
    /// Stands in for a method the interface does not have.
    unsafe extern "win64" fn call(this: *mut c_void) -> u64 {
        report(this, INDEX);
        u64::from(HRESULT::cast_unsigned(E_NOTIMPL))
    }
    }
}

macro_rules! guard_table {
    ($($index:literal)*) => {
        [$(Guard::<$index>::call as *const () as usize),*]
    };
}

/// The addresses to append to a copied vtable.
pub(crate) fn guard_slots() -> [usize; GUARD_SLOTS] {
    guard_table!(
        0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
        32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60
        61 62 63
    )
}

/// Say once which call ran past the end of a vtable.
#[inline(never)]
fn report(this: *mut c_void, index: usize) {
    let copy = if this.is_null() {
        0
    } else {
        // SAFETY: `this` is the object whose vtable pointer led here or, for a method that returns
        // a large value, the caller's buffer for it. Both are readable for a pointer's size.
        unsafe { this.cast::<usize>().read_unaligned() }
    };
    let known = COPIES
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&copy)
        .copied();
    // What a return buffer holds is different each time, and is no vtable: all count as one.
    let copy = if known.is_some() { copy } else { 0 };
    if !REPORTED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert((copy, index))
    {
        return;
    }
    let (interface, methods) = known.unwrap_or(("an unknown interface", 0));
    let caller = crate::cmdlist::capture_caller_address();
    eprintln!(
        "[nyxia-d3d12] call past the end of a vtable: {interface} slot {} (it has {methods}) \
         this={this:p} caller={caller:#x}; returning E_NOTIMPL",
        methods + index
    );
}
