//! Buffer views that travel in their own token, without a row in the token table.
//!
//! A title makes buffer views at ever new addresses, so a table of them grows for as long as it
//! runs. A view fits the 32 bytes of a token:
//!
//! | word | holds |
//! |---|---|
//! | 0 | a tag (the low 16 bits) and the view's guest address (48) |
//! | 1 | a hash of the other words: what the table sync compares |
//! | 2 | the host address (48), the stride (12) and three flags |
//! | 3 | the window's size (40), its format (8) and the registry (16) |
//!
//! A token still means what it meant when it was made, wherever the title copies it, and equal
//! views still have equal bytes. Zeros are still the null descriptor. The title sees 32 opaque
//! bytes, as before.
//!
//! The tag is in the first two bytes because guest code may keep a list of its free descriptors in
//! their first four bytes, and still copy one of them into a table. Such a descriptor must not
//! count as a token, whatever the slot held before.
//!
//! Textures and samplers stay in the table, and so does a view the words cannot hold: an address
//! of more than 48 bits, a size of 2^40, a stride of 4096, or metadata that says more than the
//! words can. Any other kind of descriptor (a structured view with a counter has a second
//! address) goes to the table too, because only [`Descriptor::Buffer`] is taken here.
//!
//! [`Descriptor::Buffer`]: gantry_host_api::descriptor::Descriptor::Buffer
//!
//! The buffer and offset behind a view ([`BufferViewMeta::slab_id`]) are not in the words. A
//! reader that needs them calls [`with_slab`].

use std::sync::atomic::{AtomicU64, Ordering};

use gantry_host_api::descriptor::BufferView;
use gantry_host_api::resource::Format;
use gantry_host_api::{BufferId, HostGpu};

use super::encoding::XBOX_DESC_TOKEN_MAGIC;
use super::storage::BufferViewMeta;
use crate::cmdlist::BufferAddressRegistry;

/// Low 16 bits of word 0 of a view's token. A table token's word 0 is
/// [`XBOX_DESC_TOKEN_MAGIC`], whose low bits differ.
pub(super) const TAG: u64 = 0x4E56;
const TAG_BITS: u32 = 16;
const _: () = assert!(XBOX_DESC_TOKEN_MAGIC & 0xFFFF != TAG);
const HASH_KEY: u64 = 0xD1B5_4A32_D192_ED03;
const LOW_48: u64 = (1 << 48) - 1;
const STRIDE_BITS: u32 = 12;
const SIZE_BITS: u32 = 40;
/// Where word 3 keeps the low 16 bits of the registry's generation.
const GENERATION_AT: u32 = 48;
const HAS_META: u64 = 1;
const IS_UAV: u64 = 2;
const IS_RTAS: u64 = 4;

/// Whether a slot whose word 0 is `w0` holds a token of either kind.
#[inline(always)]
pub(crate) fn is_token_word(w0: u64) -> bool {
    (w0 == XBOX_DESC_TOKEN_MAGIC) | (w0 & 0xFFFF == TAG)
}

/// An address the 48 bits of a word give back: the upper half of a split address space has all
/// the bits above them set.
fn fits_48(address: u64) -> bool {
    widen(address & LOW_48) == address
}

fn widen(low: u64) -> u64 {
    (((low << 16) as i64) >> 16) as u64
}

/// The finalizer of SplitMix64.
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Word 1 of the token holding `w0`, `w2` and `w3`.
fn hash(w0: u64, w2: u64, w3: u64) -> u64 {
    let h = mix(mix(mix(HASH_KEY ^ w0) ^ w2) ^ w3);
    // The table sync reads 0 as "no token" and all ones as "retired".
    if h == 0 || h == u64::MAX { 1 } else { h }
}

/// The token of `view`, or `None` when it has to go to the table. `format` is the registry's
/// number for `view.format`, 0 for none.
pub(super) fn encode(
    generation: u32,
    format: u8,
    view: &BufferView,
    meta: Option<&BufferViewMeta>,
) -> Option<[u64; 4]> {
    let (guest_va, flags) = match meta {
        None => (0, 0),
        Some(meta) => {
            if meta.size != view.size
                || meta.stride != view.stride
                || meta.format != view.format
                || meta.guest_host_bda != view.address
                // Without a guest address the buffer behind the view cannot be found again.
                || (meta.slab_id.is_some() && meta.guest_va == 0)
            {
                return None;
            }
            let uav = if meta.is_uav { IS_UAV } else { 0 };
            let rtas = if meta.is_rtas { IS_RTAS } else { 0 };
            (meta.guest_va, HAS_META | uav | rtas)
        }
    };
    if !fits_48(guest_va)
        || !fits_48(view.address)
        || view.size >> SIZE_BITS != 0
        || view.stride >> STRIDE_BITS != 0
    {
        return None;
    }
    let w0 = (guest_va << TAG_BITS) | TAG;
    let w2 =
        (view.address & LOW_48) | (u64::from(view.stride) << 48) | (flags << (48 + STRIDE_BITS));
    let w3 = view.size
        | (u64::from(format) << SIZE_BITS)
        | (u64::from(generation as u16) << GENERATION_AT);
    Some([w0, hash(w0, w2, w3), w2, w3])
}

/// Whether the words of a view's token name a format by number.
pub(super) fn has_format(words: [u64; 4]) -> bool {
    (words[3] >> SIZE_BITS) & 0xFF != 0
}

/// What a view's token holds. `formats` turns the number back into the format.
pub(super) fn decode(
    generation: u32,
    words: [u64; 4],
    formats: &[Format],
) -> Option<(BufferView, Option<BufferViewMeta>)> {
    let [w0, _, w2, w3] = words;
    if !is_view_token(words) || (w3 >> GENERATION_AT) as u16 != generation as u16 {
        return None;
    }
    let format = match ((w3 >> SIZE_BITS) & 0xFF) as usize {
        0 => None,
        number => Some(*formats.get(number - 1)?),
    };
    let address = widen(w2 & LOW_48);
    let size = w3 & ((1 << SIZE_BITS) - 1);
    let stride = ((w2 >> 48) & ((1 << STRIDE_BITS) - 1)) as u32;
    let view = BufferView {
        address,
        size,
        stride,
        format,
    };
    let flags = w2 >> (48 + STRIDE_BITS);
    let meta = (flags & HAS_META != 0).then_some(BufferViewMeta {
        slab_id: None,
        slab_offset: 0,
        size,
        stride,
        format,
        is_uav: flags & IS_UAV != 0,
        is_rtas: flags & IS_RTAS != 0,
        guest_va: widen(w0 >> TAG_BITS),
        guest_host_bda: address,
        currently_shadow: false,
    });
    Some((view, meta))
}

/// Whether `words` are a whole view token: a copy caught half written does not match its hash.
pub(super) fn is_view_token(words: [u64; 4]) -> bool {
    let [w0, w1, w2, w3] = words;
    w0 & 0xFFFF == TAG && w1 == hash(w0, w2, w3)
}

/// Views whose buffer was found only for the start of the window.
static CUT_VIEWS: AtomicU64 = AtomicU64::new(0);

/// The buffer that holds the memory of a view out of its token, or `None` when nothing that
/// covers the view's guest address now is at the view's host address: the memory was unmapped,
/// or mapped anew.
pub(crate) fn covering_buffer(
    addresses: &BufferAddressRegistry,
    host: &dyn HostGpu,
    meta: &BufferViewMeta,
) -> Option<BufferId> {
    let (id, _, left) = addresses.resolve_at_host_address(
        host,
        meta.guest_va,
        meta.size.max(1),
        meta.guest_host_bda,
    )?;
    if left < meta.size && CUT_VIEWS.fetch_add(1, Ordering::Relaxed) == 0 {
        eprintln!("[nyxia-d3d12] a buffer view reaches past the buffer that holds it");
    }
    Some(id)
}

/// Fill in the buffer and offset of the views that came out of their tokens. The caller holds the
/// lock of the map the views are in.
pub(crate) fn fill_slabs<'a>(
    views: impl Iterator<Item = &'a mut BufferViewMeta>,
    host: &dyn HostGpu,
    addresses: &BufferAddressRegistry,
) {
    for meta in views {
        *meta = with_slab(*meta, host, |meta| covering_buffer(addresses, host, meta));
    }
}

/// `meta` with the buffer and offset behind it. A view out of its token has neither; `buffer`
/// names the buffer that holds it, and the offset is the view's host address in that buffer.
/// Metadata that names a live buffer, and raytracing views, which never had one, come back
/// unchanged.
///
/// The buffer is looked up again when the one named has been destroyed: a buffer made where
/// another was gives its views the same bytes, so the table sync leaves the slot as it was.
pub(crate) fn with_slab(
    mut meta: BufferViewMeta,
    host: &dyn HostGpu,
    buffer: impl FnOnce(&BufferViewMeta) -> Option<BufferId>,
) -> BufferViewMeta {
    if meta
        .slab_id
        .is_none_or(|named| host.buffer_desc(named).is_err())
        && !meta.is_rtas
        && meta.guest_va != 0
        && let Some(id) = buffer(&meta)
        && let Ok(base) = host.buffer_address(id)
        && base != 0
        && let Some(offset) = meta.guest_host_bda.checked_sub(base)
        // The named buffer may not be the view's: a UAV clear can name any resource.
        && host.buffer_desc(id).is_ok_and(|desc| offset < desc.size)
    {
        meta.slab_id = Some(id);
        meta.slab_offset = offset;
    }
    meta
}

#[cfg(test)]
#[path = "view_token_tests.rs"]
mod tests;
