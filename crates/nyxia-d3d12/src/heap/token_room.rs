//! How full the Xbox descriptor token table is.
//!
//! A row is never given back: a title can hold a token's bytes anywhere and copy them later. So
//! the table only grows. Buffer views travel in their own tokens ([`super::view_token`]), but
//! every new texture view takes a row. A view the table has no room for gets no token, and a
//! raw copy of its descriptor then reads as null: the log says when that comes near, and when it
//! happens.

/// The part of the table, in percent, that `len` of `limit` entries has just reached.
fn reached(len: usize, limit: usize) -> Option<usize> {
    // The view that takes the table to the mark or past it, whatever the limit divides by.
    [90, 75].into_iter().find(|&percent| {
        let mark = limit as u128 * percent as u128;
        len > 0 && len as u128 * 100 >= mark && (len as u128 - 1) * 100 < mark
    })
}

/// Say so when the table has just grown to a mark.
pub(super) fn note_grown(len: usize, limit: usize) {
    if let Some(percent) = reached(len, limit) {
        eprintln!(
            "[nyxia-d3d12] warning: the descriptor token table is {percent} % full \
             ({len} of {limit}); it only grows"
        );
    }
}

/// Count a view that got no token, and say so for the first one.
pub(super) fn note_refused(refused: &mut u64, limit: usize) {
    *refused += 1;
    if *refused == 1 {
        eprintln!(
            "[nyxia-d3d12] warning: the descriptor token table is full ({limit}): new views get \
             no token, and raw copies of their descriptors read as null from now on"
        );
    }
}

#[cfg(test)]
mod tests {
    use gantry_host_api::TextureViewId;
    use gantry_host_api::descriptor::Descriptor;

    use super::*;
    use crate::heap::DescriptorRegistry;
    use crate::types::D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;

    #[test]
    fn the_marks_are_three_quarters_and_nine_tenths() {
        assert_eq!(reached(75, 100), Some(75));
        assert_eq!(reached(90, 100), Some(90));
        assert_eq!(reached(1_500_000, 2_000_000), Some(75));
        assert_eq!(reached(1_800_000, 2_000_000), Some(90));
        assert_eq!(reached(74, 100), None);
        assert_eq!(reached(100, 100), None);
        // Marks that are no whole number of views.
        assert_eq!(reached(3, 4), Some(75));
        assert_eq!(reached(4, 4), Some(90));
        assert_eq!(reached(1_887_437, 1 << 21), Some(90));
        assert_eq!(reached(1_887_438, 1 << 21), None);
    }

    #[test]
    fn a_full_table_counts_each_view_it_refuses() {
        let registry = DescriptorRegistry::new();
        registry.set_token_limit(4);
        let intern = |number: u32| {
            registry.intern_xbox_token(
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                Descriptor::Texture(TextureViewId::new(number, 1)),
                None,
            )
        };
        let first: Vec<_> = (1..=4).map(intern).collect();
        assert!(first.iter().all(Option::is_some));
        assert_eq!(registry.token_refusals(), 0);
        assert_eq!(intern(9), None);
        assert_eq!(intern(10), None);
        assert_eq!(registry.token_refusals(), 2);
        // A view the table already has keeps its token.
        assert_eq!(intern(1), first[0]);
        assert_eq!(registry.token_refusals(), 2);
    }
}
