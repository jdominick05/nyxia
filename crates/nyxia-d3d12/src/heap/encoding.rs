//! Descriptor handle and Xbox opaque CPU descriptor token encoding/constants.

use crate::types::D3D12_GPU_DESCRIPTOR_HANDLE;

/// Fixed descriptor handle increment size (32 bytes per slot).
pub const DESCRIPTOR_HANDLE_INCREMENT: usize = 32;

/// Maximum descriptor slot index encodable in the low 32 bits of an opaque GPU handle.
///
/// The largest slot offset `(count - 1) * 32` must remain within `u32`.
pub const MAX_DESCRIPTOR_GPU_HANDLE_SLOTS: u32 = 1 << 27;

/// Implementation safety cap for one descriptor heap allocation.
///
/// Chosen above the observed large shader-visible heap size (~1.25M slots) and below the GPU
/// handle encoding limit. For an unplaced host-owned heap, CPU slot storage is exactly 32
/// bytes per slot and the CPU mirror adds `count * size_of::<CpuDescriptorSlot>()` bytes, so
/// eager local backing is `count * (32 + size_of::<CpuDescriptorSlot>())` bytes (storage alone
/// is 64 MiB at the 2,097,152-slot cap). For a placed heap, guest memory owns the
/// `count * 32` descriptor bytes and Nyxia allocates only the local mirror,
/// `count * size_of::<CpuDescriptorSlot>()` bytes. Counts above this cap fail closed with
/// `E_OUTOFMEMORY` before host creation or local allocation.
pub const MAX_DESCRIPTOR_HEAP_DESCRIPTORS: u32 = 1 << 21;

const _: () = assert!(MAX_DESCRIPTOR_HEAP_DESCRIPTORS <= MAX_DESCRIPTOR_GPU_HANDLE_SLOTS);

/// 64-bit magic identifying a Nyxia-owned 32-byte opaque Xbox CPU descriptor token (`"NYXDESC1"`).
pub const XBOX_DESC_TOKEN_MAGIC: u64 = 0x4E59_5844_4553_4331;

/// Golden-ratio constant mixed into the 32-byte descriptor token integrity checksum.
const XBOX_DESC_TOKEN_CHECKSUM_KEY: u64 = 0x9E37_79B9_7F4A_7C15;

/// Bounded capacity of the device-scoped immutable Xbox descriptor token table.
pub const MAX_XBOX_DESC_TOKENS: usize = 2_000_000;

/// Compute the 64-bit integrity checksum for a 32-byte Xbox CPU descriptor token.
#[inline]
pub(crate) const fn xbox_desc_token_checksum(w0: u64, w1: u64) -> u64 {
    w0 ^ w1.rotate_left(17) ^ XBOX_DESC_TOKEN_CHECKSUM_KEY
}

/// Encode `(token_id, generation)` into a 32-byte `[u64; 4]` opaque Xbox CPU descriptor token.
#[inline]
pub(crate) const fn encode_xbox_desc_token(token_id: u32, generation: u32) -> [u64; 4] {
    let w0 = XBOX_DESC_TOKEN_MAGIC;
    let w1 = (token_id as u64) | ((generation as u64) << 32);
    let w2 = xbox_desc_token_checksum(w0, w1);
    [w0, w1, w2, 0]
}

/// Decode and integrity-check a 32-byte `[u64; 4]` opaque Xbox CPU descriptor token.
///
/// Returns `(token_id, generation, packed_w1)` on success.
#[inline]
pub(crate) const fn decode_xbox_desc_token(words: [u64; 4]) -> Option<(u32, u32, u64)> {
    let [w0, w1, w2, w3] = words;
    if w0 != XBOX_DESC_TOKEN_MAGIC || w1 == 0 || w3 != 0 {
        return None;
    }
    if w2 != xbox_desc_token_checksum(w0, w1) {
        return None;
    }
    let token_id = w1 as u32;
    let generation = (w1 >> 32) as u32;
    if token_id == 0 || generation == 0 {
        return None;
    }
    Some((token_id, generation, w1))
}

/// Encode `(heap_id, slot)` into a `D3D12_GPU_DESCRIPTOR_HANDLE`.
#[inline]
pub const fn encode_gpu_handle(heap_id: u32, slot: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
    D3D12_GPU_DESCRIPTOR_HANDLE {
        ptr: ((heap_id as u64) << 32) | ((slot as u64) * DESCRIPTOR_HANDLE_INCREMENT as u64),
    }
}

/// Decode `(heap_id, slot)` from a `D3D12_GPU_DESCRIPTOR_HANDLE`.
///
/// Rejects a zero heap id and a low slot offset that is not an exact multiple of the
/// uniform 32-byte descriptor increment.
#[inline]
pub const fn decode_gpu_handle(handle: D3D12_GPU_DESCRIPTOR_HANDLE) -> Option<(u32, u32)> {
    let heap_id = (handle.ptr >> 32) as u32;
    if heap_id == 0 {
        return None;
    }
    let offset = handle.ptr & 0xFFFF_FFFF;
    if offset % (DESCRIPTOR_HANDLE_INCREMENT as u64) != 0 {
        return None;
    }
    let slot = (offset / DESCRIPTOR_HANDLE_INCREMENT as u64) as u32;
    Some((heap_id, slot))
}
