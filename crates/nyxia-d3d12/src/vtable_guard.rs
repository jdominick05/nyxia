//! Guard slots behind every copied COM vtable. A caller that uses a method index past
//! the end of an interface reaches a stub that names the interface and the index, not
//! whatever the heap holds there.

use std::collections::HashSet;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::sync::{LazyLock, Mutex, PoisonError};

use crate::com::{ComVtable, E_NOTIMPL, HRESULT};

/// Slots appended after the last method of a copied vtable.
pub(crate) const GUARD_SLOTS: usize = 64;

/// Calls already reported, by interface and guard index.
static REPORTED: LazyLock<Mutex<HashSet<(&'static str, usize)>>> = LazyLock::new(Mutex::default);

/// The guard `INDEX` slots past the end of `V`. It knows the interface by its type: the first
/// argument need not be the object, since a method that returns a large value gets the caller's
/// buffer there.
struct Guard<V, const INDEX: usize>(PhantomData<V>);

impl<V: ComVtable, const INDEX: usize> Guard<V, INDEX> {
    nyxia_guest_fn! {
    /// Stands in for a method the interface does not have.
    unsafe extern "win64" fn call(first: *mut c_void) -> u64 {
        let methods = size_of::<V>() / size_of::<usize>();
        report(std::any::type_name::<V>(), methods, INDEX, first);
        u64::from(HRESULT::cast_unsigned(E_NOTIMPL))
    }
    }
}

macro_rules! guard_table {
    ($vtable:ty: $($index:literal)*) => {
        [$(Guard::<$vtable, $index>::call as *const () as usize),*]
    };
}

/// The addresses to append to a copy of a vtable of type `V`.
pub(crate) fn guard_slots<V: ComVtable>() -> [usize; GUARD_SLOTS] {
    guard_table!(
        V: 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
        32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60
        61 62 63
    )
}

/// Say once which call ran past the end of a vtable. `first` is shown, never read.
#[inline(never)]
fn report(interface: &'static str, methods: usize, index: usize, first: *mut c_void) {
    if !REPORTED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert((interface, index))
    {
        return;
    }
    let caller = crate::cmdlist::capture_caller_address();
    eprintln!(
        "[nyxia-d3d12] call past the end of a vtable: {interface} slot {} (it has {methods}) \
         first_argument={first:p} caller={caller:#x}; returning E_NOTIMPL",
        methods + index
    );
}

/// Whether a call `index` slots past the end of `V` has been reported.
#[cfg(test)]
pub(crate) fn was_reported<V: ComVtable>(index: usize) -> bool {
    REPORTED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .contains(&(std::any::type_name::<V>(), index))
}
